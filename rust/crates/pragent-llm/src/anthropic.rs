//! The Anthropic Messages API.
//!
//! Three things differ from the OpenAI shape and all three are load-bearing:
//!
//! - the system prompt is a top-level `system` field, not a message;
//! - `max_tokens` is required on every request;
//! - prompt caching is expressed as `cache_control` blocks on the system prompt and the last user
//!   message, and extended/adaptive thinking changes sampling (`temperature` must be 1, or absent
//!   for adaptive models).
//!
//! Python reaches this API through LiteLLM with `cache_control_injection_points`, `thinking` and
//! `output_config`, so the port keeps the same request shape and reads the same request params.

use std::time::Duration;

use futures::StreamExt;
use pragent_core::llm::{AiError, AiErrorKind, ChatRequest, ChatResponse, Role};
use reqwest::Client;
use serde_json::{Map, Value, json};

use crate::backend::{
    DeltaSink, ProviderKind, Route, execute, failure_from_response, failure_from_transport, join_url,
    with_extra_headers,
};
use crate::error::{classify_status, is_truncated_finish_reason, malformed, redact, truncated};
use crate::params::RequestParams;
use crate::policy::AttemptFailure;
use crate::sse::SseDecoder;
use crate::usage;

/// The Anthropic backend.
#[derive(Debug, Clone)]
pub struct AnthropicBackend {
    route: Route,
    client: Client,
}

impl AnthropicBackend {
    /// Build the backend for a resolved route.
    pub fn new(route: Route, client: Client) -> Self {
        Self { route, client }
    }

    fn provider_name(&self) -> &'static str {
        ProviderKind::Anthropic.as_str()
    }

    fn endpoint(&self) -> String {
        join_url(&self.route.base_url, "v1/messages")
    }

    fn headers(&self, request: &ChatRequest) -> Vec<(String, String)> {
        let params = RequestParams::new(&request.params);
        let mut headers = vec![
            ("Content-Type".to_string(), "application/json".to_string()),
            (
                "anthropic-version".to_string(),
                self.route
                    .api_version
                    .clone()
                    .unwrap_or_else(|| "2023-06-01".to_string()),
            ),
        ];
        if let Some(key) = &self.route.api_key {
            headers.push(("x-api-key".to_string(), key.expose().to_string()));
        }
        let betas = params.strings("anthropic.beta");
        if !betas.is_empty() {
            headers.push(("anthropic-beta".to_string(), betas.join(",")));
        }
        headers
    }

    /// Build the Messages request body.
    pub fn body(&self, request: &ChatRequest) -> Result<Value, AiError> {
        let params = RequestParams::new(&request.params);
        let max_tokens = request.max_tokens.ok_or_else(|| {
            AiError::new(
                self.provider_name(),
                AiErrorKind::BadRequest,
                "the Anthropic Messages API requires max_tokens",
            )
        })?;
        let cache_points = params.cache_points();
        let (system, messages) = split_system(&request.messages);
        let mut body = Map::new();
        body.insert("model".to_string(), Value::String(request.model.clone()));
        body.insert("max_tokens".to_string(), json!(max_tokens));

        let system_value = match params.get("anthropic.system") {
            Some(explicit) => Some(explicit.clone()),
            None => encode_system(&system, cache_points.iter().any(|point| point.location == "system")),
        };
        if let Some(system) = system_value {
            body.insert("system".to_string(), system);
        }

        let mut encoded = messages;
        if let Some(temperature) = request.temperature {
            body.insert("temperature".to_string(), json!(temperature));
        }
        if request.stream {
            body.insert("stream".to_string(), Value::Bool(true));
        }
        if let Some(thinking) = params.thinking("anthropic") {
            body.insert("thinking".to_string(), thinking.clone());
        }
        if let Some(output_config) = params.get("anthropic.output_config") {
            body.insert("output_config".to_string(), output_config.clone());
        }
        if let Some(user) = params.str("user") {
            body.insert("metadata".to_string(), json!({"user_id": user}));
        }
        if let Some(extra) = params.get("extra_body").and_then(Value::as_object) {
            body.extend(extra.clone());
        }
        if encoded.is_empty() {
            return Err(AiError::new(
                self.provider_name(),
                AiErrorKind::BadRequest,
                "the Anthropic Messages API requires at least one message",
            ));
        }
        // A message-level cache point marks the last content block of the message it names, which
        // is how `cache_control_injection_points` decides where the cached prefix ends.
        if cache_points.iter().any(|point| point.location == "message") {
            if let Some(Value::Array(blocks)) = encoded.last_mut().and_then(|message| message.get_mut("content")) {
                if let Some(block) = blocks.last_mut() {
                    block["cache_control"] = json!({"type": "ephemeral"});
                }
            }
        }
        body.insert("messages".to_string(), Value::Array(encoded));
        Ok(Value::Object(body))
    }

    fn parse_message(&self, request: &ChatRequest, payload: &Value) -> Result<ChatResponse, AttemptFailure> {
        if payload.get("type").and_then(Value::as_str) == Some("error") {
            let error = payload.get("error").cloned().unwrap_or(Value::Null);
            let message = error.get("message").and_then(Value::as_str).unwrap_or("provider error");
            let status = error
                .get("type")
                .and_then(Value::as_str)
                .map(status_for_anthropic_type)
                .unwrap_or(400);
            let mut classified = classify_status(self.provider_name(), status, message);
            classified.message = redact(&classified.message, &self.route.secrets());
            return Err(AttemptFailure::new(classified));
        }
        let content = payload
            .get("content")
            .and_then(Value::as_array)
            .map(|blocks| {
                blocks
                    .iter()
                    .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
                    .filter_map(|block| block.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default();
        let stop_reason = payload.get("stop_reason").and_then(Value::as_str).map(str::to_string);
        let content = empty_answer_check(self.provider_name(), content, stop_reason.as_deref())?;
        Ok(ChatResponse {
            content,
            model: payload
                .get("model")
                .and_then(Value::as_str)
                .filter(|model| !model.is_empty())
                .unwrap_or(&request.model)
                .to_string(),
            usage: usage::from_anthropic(payload),
            finish_reason: stop_reason,
            cost_usd: usage::cost_usd(payload),
            raw: payload.clone(),
        })
    }

    async fn send_json(&self, request: &ChatRequest, timeout: Duration) -> Result<ChatResponse, AttemptFailure> {
        let body = self.body(request).map_err(AttemptFailure::new)?;
        let mut builder = self.client.post(self.endpoint()).json(&body);
        for (name, value) in self.headers(request) {
            builder = builder.header(name, value);
        }
        let response = execute(self.provider_name(), with_extra_headers(builder, request), timeout).await?;
        if !response.status().is_success() {
            return Err(failure_from_response(self.provider_name(), response, &self.route.secrets()).await);
        }
        let payload: Value = response.json().await.map_err(|error| {
            AttemptFailure::new(malformed(
                self.provider_name(),
                &format!("answer could not be decoded as JSON: {error}"),
            ))
        })?;
        self.parse_message(request, &payload)
    }

    async fn send_stream(
        &self,
        request: &ChatRequest,
        timeout: Duration,
        mut sink: Option<DeltaSink<'_>>,
    ) -> Result<ChatResponse, AttemptFailure> {
        let body = self.body(request).map_err(AttemptFailure::new)?;
        let mut builder = self.client.post(self.endpoint()).json(&body);
        for (name, value) in self.headers(request) {
            builder = builder.header(name, value);
        }
        let response = execute(self.provider_name(), with_extra_headers(builder, request), timeout).await?;
        if !response.status().is_success() {
            return Err(failure_from_response(self.provider_name(), response, &self.route.secrets()).await);
        }

        let mut decoder = SseDecoder::new();
        let mut content = String::new();
        let mut stop_reason: Option<String> = None;
        let mut usage_value = Value::Null;
        let mut model = request.model.clone();
        let mut raw_events: Vec<Value> = Vec::new();
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|error| failure_from_transport(self.provider_name(), &error))?;
            for event in decoder.push(&chunk) {
                let Ok(payload) = serde_json::from_str::<Value>(event.data.trim()) else {
                    continue;
                };
                match event.event.as_deref().unwrap_or_default() {
                    "message_start" => {
                        if let Some(message) = payload.get("message") {
                            if let Some(reported) = message.get("model").and_then(Value::as_str) {
                                model = reported.to_string();
                            }
                            if let Some(reported) = message.get("usage") {
                                usage_value = json!({"usage": reported});
                            }
                        }
                    }
                    "content_block_delta" => {
                        if let Some(delta) = payload
                            .get("delta")
                            .and_then(|delta| delta.get("text"))
                            .and_then(Value::as_str)
                        {
                            content.push_str(delta);
                            if let Some(sink) = sink.as_deref_mut() {
                                sink(delta);
                            }
                        }
                    }
                    "message_delta" => {
                        if let Some(reason) = payload
                            .get("delta")
                            .and_then(|delta| delta.get("stop_reason"))
                            .and_then(Value::as_str)
                        {
                            stop_reason = Some(reason.to_string());
                        }
                        if let Some(output) = payload.get("usage").and_then(|usage| usage.get("output_tokens")) {
                            if let Some(existing) = usage_value.get_mut("usage").and_then(Value::as_object_mut) {
                                existing.insert("output_tokens".to_string(), output.clone());
                            }
                        }
                    }
                    "error" => {
                        let message = payload
                            .get("error")
                            .and_then(|error| error.get("message"))
                            .and_then(Value::as_str)
                            .unwrap_or("stream error");
                        let status = payload
                            .get("error")
                            .and_then(|error| error.get("type"))
                            .and_then(Value::as_str)
                            .map(status_for_anthropic_type)
                            .unwrap_or(400);
                        let mut classified = classify_status(self.provider_name(), status, message);
                        classified.message = redact(&classified.message, &self.route.secrets());
                        return Err(AttemptFailure::new(classified));
                    }
                    _ => {}
                }
                raw_events.push(payload);
            }
        }
        let content = empty_answer_check(self.provider_name(), content, stop_reason.as_deref())?;
        Ok(ChatResponse {
            content,
            model,
            usage: usage::from_anthropic(&usage_value),
            finish_reason: stop_reason,
            cost_usd: usage::cost_usd(&usage_value),
            raw: Value::Array(raw_events),
        })
    }
}

#[async_trait::async_trait]
impl crate::backend::Backend for AnthropicBackend {
    fn provider(&self) -> &'static str {
        self.provider_name()
    }

    async fn send(&self, request: &ChatRequest, sink: Option<DeltaSink<'_>>) -> Result<ChatResponse, AttemptFailure> {
        let timeout = Duration::from_secs(
            RequestParams::new(&request.params)
                .u32("timeout_seconds")
                .filter(|seconds| *seconds > 0)
                .map_or(600, u64::from),
        );
        if request.stream {
            self.send_stream(request, timeout, sink).await
        } else {
            self.send_json(request, timeout).await
        }
    }
}

/// Split the messages into the top-level system prompt and the conversation.
fn split_system(messages: &[pragent_core::llm::ChatMessage]) -> (Vec<String>, Vec<Value>) {
    let mut system = Vec::new();
    let mut conversation = Vec::new();
    for message in messages {
        if message.role == Role::System {
            system.push(message.content.clone());
            continue;
        }
        // The Messages API only knows `user` and `assistant`; a tool result is user content.
        let role = match message.role {
            Role::Assistant => "assistant",
            _ => "user",
        };
        let mut blocks = Vec::new();
        if !message.content.is_empty() {
            blocks.push(json!({"type": "text", "text": message.content}));
        }
        for image in &message.images {
            let source = match &image.source {
                pragent_core::llm::ImageSource::Url(url) => json!({"type": "url", "url": url}),
                pragent_core::llm::ImageSource::Base64(data) => {
                    json!({"type": "base64", "media_type": image.mime, "data": data})
                }
            };
            blocks.push(json!({"type": "image", "source": source}));
        }
        conversation.push(json!({"role": role, "content": blocks}));
    }
    (system, conversation)
}

/// Encode the system prompt, marking it cacheable when a cache point asks for it.
fn encode_system(system: &[String], cache: bool) -> Option<Value> {
    if system.is_empty() {
        return None;
    }
    let text = system.join("\n\n");
    if !cache {
        return Some(Value::String(text));
    }
    Some(json!([{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]))
}

/// Map an Anthropic error `type` onto the HTTP status the shared classifier understands.
fn status_for_anthropic_type(kind: &str) -> u16 {
    match kind {
        "authentication_error" => 401,
        "permission_error" => 403,
        "not_found_error" => 404,
        "rate_limit_error" => 429,
        "timeout_error" => 408,
        "overloaded_error" | "api_error" => 500,
        "invalid_request_error" => 400,
        _ => 400,
    }
}

fn empty_answer_check(provider: &str, content: String, stop_reason: Option<&str>) -> Result<String, AttemptFailure> {
    if content.trim().is_empty() {
        if stop_reason.is_some_and(is_truncated_finish_reason) {
            return Err(AttemptFailure::new(truncated(provider)));
        }
        return Err(AttemptFailure::new(AiError::new(
            provider,
            AiErrorKind::Malformed,
            "provider returned an empty answer",
        )));
    }
    Ok(content)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use pragent_core::llm::ChatMessage;
    use serde_json::json;

    use super::*;
    use crate::settings::Secret;

    fn backend() -> AnthropicBackend {
        let route = Route {
            kind: ProviderKind::Anthropic,
            requested_model: "claude-sonnet-4-6".to_string(),
            model: "claude-sonnet-4-6".to_string(),
            base_url: "http://127.0.0.1:1".to_string(),
            api_key: Some(Secret::new("sk-ant-test")),
            api_version: Some("2023-06-01".to_string()),
            deployment: None,
            organization: None,
            region: None,
            project: None,
            location: None,
            aws_access_key_id: None,
            aws_secret_access_key: None,
            aws_session_token: None,
        };
        AnthropicBackend::new(route, Client::new())
    }

    fn request() -> ChatRequest {
        let mut request = ChatRequest::new(
            "claude-sonnet-4-6",
            vec![
                ChatMessage::system("be careful"),
                ChatMessage::user("hello"),
                ChatMessage::new(Role::Assistant, "hi"),
                ChatMessage::user("and again"),
            ],
        );
        request.max_tokens = Some(1024);
        request.temperature = Some(0.2);
        request
    }

    #[test]
    fn system_prompt_is_hoisted_out_of_the_messages() {
        let body = backend().body(&request()).unwrap();
        assert_eq!(body["system"], json!("be careful"));
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0]["role"], json!("user"));
        assert_eq!(messages[1]["role"], json!("assistant"));
    }

    #[test]
    fn max_tokens_is_required() {
        let mut request = request();
        request.max_tokens = None;
        let error = backend().body(&request).unwrap_err();
        assert_eq!(error.kind, AiErrorKind::BadRequest);
        assert!(error.message.contains("max_tokens"));
    }

    #[test]
    fn cache_control_marks_the_system_prompt_and_the_last_message() {
        let mut request = request();
        request.params =
            json!({"anthropic": {"cache_control": [{"location": "system"}, {"location": "message", "role": "user"}]}});
        let body = backend().body(&request).unwrap();
        assert_eq!(body["system"][0]["cache_control"]["type"], json!("ephemeral"));
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(
            messages.last().unwrap()["content"][0]["cache_control"]["type"],
            json!("ephemeral")
        );
    }

    #[test]
    fn thinking_and_output_config_reach_the_body() {
        let mut request = request();
        request.temperature = None;
        request.params = json!({"anthropic": {
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high"},
            "beta": ["interleaved-thinking-2025-05-14"]
        }});
        let body = backend().body(&request).unwrap();
        assert_eq!(body["thinking"]["type"], json!("adaptive"));
        assert_eq!(body["output_config"]["effort"], json!("high"));
        assert!(body.get("temperature").is_none());
        let headers = backend().headers(&request);
        assert!(headers.contains(&(
            "anthropic-beta".to_string(),
            "interleaved-thinking-2025-05-14".to_string()
        )));
        assert!(headers.contains(&("x-api-key".to_string(), "sk-ant-test".to_string())));
    }

    #[test]
    fn responses_join_text_blocks_and_count_cached_tokens() {
        let payload = json!({
            "model": "claude-sonnet-4-6",
            "content": [{"type": "thinking"}, {"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "cache_read_input_tokens": 100, "output_tokens": 2}
        });
        let response = backend().parse_message(&request(), &payload).unwrap();
        assert_eq!(response.content, "ab");
        assert_eq!(response.usage.prompt_tokens, 105);
        assert_eq!(response.finish_reason.as_deref(), Some("end_turn"));
    }

    #[test]
    fn error_payloads_map_their_type_onto_a_status() {
        let payload = json!({"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}});
        let failure = backend().parse_message(&request(), &payload).unwrap_err();
        assert_eq!(failure.error.kind, AiErrorKind::RateLimited);
        let payload = json!({"type": "error", "error": {"type": "authentication_error", "message": "bad sk-ant-test"}});
        let failure = backend().parse_message(&request(), &payload).unwrap_err();
        assert_eq!(failure.error.kind, AiErrorKind::Auth);
        assert!(!failure.error.message.contains("sk-ant-test"));
    }

    #[test]
    fn a_truncated_empty_answer_is_a_failure() {
        let payload = json!({"content": [], "stop_reason": "max_tokens"});
        let failure = backend().parse_message(&request(), &payload).unwrap_err();
        assert!(failure.is_truncated());
    }
}
