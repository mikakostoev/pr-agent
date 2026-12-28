//! The OpenAI-compatible core: OpenAI, Azure OpenAI, OpenRouter and any compatible base URL.
//!
//! One implementation covers all four because they share `/chat/completions` and the same message
//! shape; only the endpoint, the authentication header, the deployment path and a handful of body
//! extras differ. Python reaches them through LiteLLM, which dispatches on the model prefix
//! (`openai/`, `azure/`, `openrouter/`, or a raw id against `OPENAI.API_BASE`).

use std::time::Duration;

use futures::StreamExt;
use pragent_core::llm::{AiError, AiErrorKind, ChatMessage, ChatRequest, ChatResponse, ImageSource, Role};
use reqwest::Client;
use serde_json::{Map, Value, json};

use crate::backend::{
    DeltaSink, OPENROUTER_APP_TITLE, OPENROUTER_SITE_URL, ProviderKind, Route, execute, failure_from_response,
    failure_from_transport, join_url, with_extra_headers,
};
use crate::error::{classify_status, is_truncated_finish_reason, malformed, redact, truncated};
use crate::model::output_token_param;
use crate::params::RequestParams;
use crate::policy::{AttemptFailure, ReasoningEffort};
use crate::settings::OpenRouterSettings;
use crate::sse::SseDecoder;
use crate::usage;

/// The OpenAI-compatible backend.
#[derive(Debug, Clone)]
pub struct OpenAiBackend {
    route: Route,
    openrouter: OpenRouterSettings,
    client: Client,
}

impl OpenAiBackend {
    /// Build the backend for a resolved route.
    pub fn new(route: Route, openrouter: OpenRouterSettings, client: Client) -> Self {
        Self {
            route,
            openrouter,
            client,
        }
    }

    fn provider(&self) -> &'static str {
        self.route.kind.as_str()
    }

    fn endpoint(&self, request: &ChatRequest) -> String {
        match self.route.kind {
            ProviderKind::Azure => {
                let deployment = RequestParams::new(&request.params)
                    .str("azure.deployment_id")
                    .or(self.route.deployment.as_deref())
                    .unwrap_or(&self.route.model);
                let api_version = RequestParams::new(&request.params)
                    .str("azure.api_version")
                    .or(self.route.api_version.as_deref())
                    .unwrap_or("2024-02-01");
                format!(
                    "{}?api-version={api_version}",
                    join_url(
                        &self.route.base_url,
                        &format!("openai/deployments/{deployment}/chat/completions")
                    )
                )
            }
            _ => join_url(&self.route.base_url, "chat/completions"),
        }
    }

    fn wire_model(&self, request: &ChatRequest) -> String {
        let params = RequestParams::new(&request.params);
        let base = match self.route.kind {
            ProviderKind::OpenRouter => params
                .str("openrouter.base_model")
                .map(str::to_string)
                .unwrap_or_else(|| request.model.clone()),
            _ => request.model.clone(),
        };
        match params.str("openrouter.route") {
            Some(route @ ("nitro" | "floor")) if self.route.kind == ProviderKind::OpenRouter => {
                format!("{base}:{route}")
            }
            _ => base,
        }
    }

    fn headers(&self, request: &ChatRequest) -> Vec<(String, String)> {
        let mut headers = vec![("Content-Type".to_string(), "application/json".to_string())];
        if let Some(key) = &self.route.api_key {
            match self.route.kind {
                ProviderKind::Azure => headers.push(("api-key".to_string(), key.expose().to_string())),
                _ => headers.push(("Authorization".to_string(), format!("Bearer {}", key.expose()))),
            }
        }
        if let Some(organization) = &self.route.organization {
            headers.push(("OpenAI-Organization".to_string(), organization.clone()));
        }
        if self.route.kind == ProviderKind::OpenRouter {
            let params = RequestParams::new(&request.params);
            headers.push(("HTTP-Referer".to_string(), OPENROUTER_SITE_URL.to_string()));
            headers.push(("X-Title".to_string(), OPENROUTER_APP_TITLE.to_string()));
            headers.push(("X-OpenRouter-Title".to_string(), OPENROUTER_APP_TITLE.to_string()));
            if let Some(session) = params.str("session_id") {
                headers.push(("X-Session-Id".to_string(), session.to_string()));
            }
        }
        headers
    }

    /// Build the request body, including OpenRouter routing and reasoning extras.
    pub fn body(&self, request: &ChatRequest) -> Value {
        let params = RequestParams::new(&request.params);
        let mut body = Map::new();
        if self.route.kind != ProviderKind::Azure {
            body.insert("model".to_string(), Value::String(self.wire_model(request)));
        }
        body.insert("messages".to_string(), Value::Array(encode_messages(&request.messages)));

        if let Some(temperature) = request.temperature {
            body.insert("temperature".to_string(), json!(temperature));
        }
        if let Some(max_tokens) = request.max_tokens {
            let key = match self.route.kind {
                ProviderKind::OpenRouter => "max_tokens",
                _ => output_token_param(&request.model),
            };
            body.insert(key.to_string(), json!(max_tokens));
        }
        if request.stream {
            body.insert("stream".to_string(), Value::Bool(true));
            body.insert("stream_options".to_string(), json!({"include_usage": true}));
        }
        if let Some(user) = params.str("user") {
            body.insert("user".to_string(), Value::String(user.to_string()));
        }
        if let Some(seed) = params.get("seed") {
            body.insert("seed".to_string(), seed.clone());
        }

        let mut extra_body = Map::new();
        if let Some(configured) = params.get("extra_body").and_then(Value::as_object) {
            extra_body.extend(configured.clone());
        }
        match self.route.kind {
            ProviderKind::OpenRouter => {
                self.apply_openrouter_controls(request, &mut body, &mut extra_body);
            }
            _ => {
                if let Some(effort) = params.str("reasoning_effort") {
                    body.insert("reasoning_effort".to_string(), Value::String(effort.to_string()));
                }
                if let Some(service_tier) = params.get("service_tier") {
                    body.insert("service_tier".to_string(), service_tier.clone());
                }
            }
        }
        body.extend(extra_body);
        Value::Object(body)
    }

    fn apply_openrouter_controls(
        &self,
        request: &ChatRequest,
        body: &mut Map<String, Value>,
        extra: &mut Map<String, Value>,
    ) {
        let params = RequestParams::new(&request.params);
        // Provider routing: `only` is a hard allowlist and wins over `order`.
        let provider_override = params.get("openrouter.provider").and_then(Value::as_object);
        if let Some(provider) = provider_override {
            extra.insert("provider".to_string(), Value::Object(provider.clone()));
        } else if !self.openrouter.provider_only.is_empty() {
            extra.insert("provider".to_string(), json!({"only": self.openrouter.provider_only}));
        } else if !self.openrouter.provider_order.is_empty() {
            extra.insert(
                "provider".to_string(),
                json!({
                    "order": self.openrouter.provider_order,
                    "allow_fallbacks": self.openrouter.allow_fallbacks,
                }),
            );
        }
        if let Some(transforms) = params.get("openrouter.transforms") {
            extra.insert("transforms".to_string(), transforms.clone());
        }

        // Reasoning: an explicit token budget wins over an effort level, as in Python.
        let mut reasoning = Map::new();
        let inherited = params
            .str("reasoning_effort")
            .map(str::to_string)
            .or_else(|| self.openrouter.reasoning_effort.clone())
            .and_then(|value| value.parse::<ReasoningEffort>().ok())
            .map(|effort| effort.as_str().to_string());
        let max_tokens = params
            .u32("openrouter.reasoning_max_tokens")
            .unwrap_or(self.openrouter.reasoning_max_tokens);
        let disabled = inherited.as_deref() == Some("none");
        if disabled {
            reasoning.insert("enabled".to_string(), Value::Bool(false));
        } else if max_tokens > 0 {
            reasoning.insert("max_tokens".to_string(), json!(max_tokens));
        } else if let Some(effort) = inherited {
            // OpenRouter speaks `xhigh` where the config says `max`.
            let effort = if effort == ReasoningEffort::Max.as_str() {
                "xhigh"
            } else {
                &effort
            };
            reasoning.insert("effort".to_string(), Value::String(effort.to_string()));
        }
        if !reasoning.is_empty() {
            extra.insert("reasoning".to_string(), Value::Object(reasoning));
        }

        // Output cap: `[openrouter].max_tokens` clamps the request's own cap.
        let cap = self.openrouter.max_tokens;
        if cap > 0 {
            let existing = body
                .get("max_tokens")
                .and_then(Value::as_u64)
                .and_then(|value| u32::try_from(value).ok());
            let effective = existing.map_or(cap, |existing| existing.min(cap));
            body.insert("max_tokens".to_string(), json!(effective));
        }
        // Ask for the cost-inclusive usage block so `cost_usd` can be reported.
        let include = params.bool("openrouter.usage").unwrap_or(true);
        if include {
            extra.insert("usage".to_string(), json!({"include": true}));
        }
    }

    fn parse_completion(&self, request: &ChatRequest, payload: &Value) -> Result<ChatResponse, AttemptFailure> {
        if let Some(error) = payload.get("error").filter(|error| !error.is_null()) {
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| error.to_string());
            let mut classified = classify_status(self.provider(), error_status(error), &message);
            classified.message = redact(&classified.message, &self.route.secrets());
            return Err(AttemptFailure::new(classified));
        }
        let choice = payload.get("choices").and_then(|choices| choices.get(0));
        let content = choice
            .and_then(|choice| choice.get("message"))
            .and_then(|message| message.get("content"))
            .map(text_content)
            .unwrap_or_default();
        let finish_reason = choice
            .and_then(|choice| choice.get("finish_reason"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let model = payload
            .get("model")
            .and_then(Value::as_str)
            .filter(|model| !model.is_empty())
            .unwrap_or(&request.model)
            .to_string();
        let content = empty_answer_check(self.provider(), content, finish_reason.as_deref())?;
        Ok(ChatResponse {
            content,
            model,
            usage: usage::from_openai(payload),
            finish_reason,
            cost_usd: usage::cost_usd(payload),
            raw: payload.clone(),
        })
    }

    async fn send_json(&self, request: &ChatRequest, timeout: Duration) -> Result<ChatResponse, AttemptFailure> {
        let builder = self.client.post(self.endpoint(request)).json(&self.body(request));
        let mut builder = builder;
        for (name, value) in self.headers(request) {
            builder = builder.header(name, value);
        }
        let response = execute(self.provider(), with_extra_headers(builder, request), timeout).await?;
        let status = response.status();
        if !status.is_success() {
            return Err(failure_from_response(self.provider(), response, &self.route.secrets()).await);
        }
        let payload: Value = response.json().await.map_err(|error| {
            AttemptFailure::new(malformed(
                self.provider(),
                &format!("answer could not be decoded as JSON: {error}"),
            ))
        })?;
        self.parse_completion(request, &payload)
    }

    async fn send_stream(
        &self,
        request: &ChatRequest,
        timeout: Duration,
        mut sink: Option<DeltaSink<'_>>,
    ) -> Result<ChatResponse, AttemptFailure> {
        let mut builder = self.client.post(self.endpoint(request)).json(&self.body(request));
        for (name, value) in self.headers(request) {
            builder = builder.header(name, value);
        }
        let response = execute(self.provider(), with_extra_headers(builder, request), timeout).await?;
        if !response.status().is_success() {
            return Err(failure_from_response(self.provider(), response, &self.route.secrets()).await);
        }

        let mut decoder = SseDecoder::new();
        let mut content = String::new();
        let mut finish_reason: Option<String> = None;
        let mut payloads: Vec<Value> = Vec::new();
        let mut model = request.model.clone();
        let mut raw_usage = Value::Null;
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|error| failure_from_transport(self.provider(), &error))?;
            for event in decoder.push(&chunk) {
                if event.data.trim() == "[DONE]" {
                    continue;
                }
                let Ok(payload) = serde_json::from_str::<Value>(event.data.trim()) else {
                    // OpenRouter interleaves `: OPENROUTER PROCESSING` keep-alives as comments.
                    continue;
                };
                if let Some(error) = payload.get("error").filter(|error| !error.is_null()) {
                    let message = error.get("message").and_then(Value::as_str).unwrap_or("stream error");
                    let mut classified = classify_status(self.provider(), error_status(error), message);
                    classified.message = redact(&classified.message, &self.route.secrets());
                    return Err(AttemptFailure::new(classified));
                }
                if let Some(reported) = payload
                    .get("model")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty())
                {
                    model = reported.to_string();
                }
                if let Some(reported) = payload.get("usage").filter(|usage| !usage.is_null()) {
                    raw_usage = json!({"usage": reported});
                }
                if let Some(choice) = payload.get("choices").and_then(|choices| choices.get(0)) {
                    if let Some(delta) = choice
                        .get("delta")
                        .and_then(|delta| delta.get("content"))
                        .and_then(Value::as_str)
                    {
                        content.push_str(delta);
                        if let Some(sink) = sink.as_deref_mut() {
                            sink(delta);
                        }
                    }
                    if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                        finish_reason = Some(reason.to_string());
                    }
                }
                payloads.push(payload);
            }
        }
        let used_usage = if raw_usage.is_null() {
            payloads.last().cloned().unwrap_or(Value::Null)
        } else {
            raw_usage
        };
        let content = empty_answer_check(self.provider(), content, finish_reason.as_deref())?;
        Ok(ChatResponse {
            content,
            model,
            usage: usage::from_openai(&used_usage),
            finish_reason,
            cost_usd: usage::cost_usd(&used_usage),
            raw: Value::Array(payloads),
        })
    }
}

#[async_trait::async_trait]
impl crate::backend::Backend for OpenAiBackend {
    fn provider(&self) -> &'static str {
        self.route.kind.as_str()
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

/// Encode messages, including image parts, as the OpenAI chat shape.
fn encode_messages(messages: &[ChatMessage]) -> Vec<Value> {
    messages
        .iter()
        .map(|message| {
            let mut object = Map::new();
            object.insert("role".to_string(), Value::String(role_name(message.role).to_string()));
            if let Some(name) = &message.name {
                object.insert("name".to_string(), Value::String(name.clone()));
            }
            if message.images.is_empty() {
                object.insert("content".to_string(), Value::String(message.content.clone()));
            } else {
                let mut parts = vec![json!({"type": "text", "text": message.content})];
                for image in &message.images {
                    let url = match &image.source {
                        ImageSource::Url(url) => url.clone(),
                        ImageSource::Base64(data) => format!("data:{};base64,{data}", image.mime),
                    };
                    parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
                }
                object.insert("content".to_string(), Value::Array(parts));
            }
            Value::Object(object)
        })
        .collect()
}

fn role_name(role: Role) -> &'static str {
    role.as_str()
}

/// Flatten a content value that is either a string or an array of text parts.
fn text_content(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Reject an answer the provider truncated at the output cap before it wrote anything.
fn empty_answer_check(provider: &str, content: String, finish_reason: Option<&str>) -> Result<String, AttemptFailure> {
    if content.trim().is_empty() {
        if finish_reason.is_some_and(is_truncated_finish_reason) {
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

/// The HTTP status an error payload implies, when the provider nests one.
fn error_status(error: &Value) -> u16 {
    error
        .get("code")
        .or_else(|| error.get("status"))
        .and_then(Value::as_u64)
        .and_then(|code| u16::try_from(code).ok())
        .filter(|code| (400..600).contains(code))
        .unwrap_or(400)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use pragent_core::llm::{ChatMessage, ImagePart};

    use super::*;

    fn backend(kind: ProviderKind) -> OpenAiBackend {
        let route = Route {
            kind,
            requested_model: "gpt-4o-mini".to_string(),
            model: "gpt-4o-mini".to_string(),
            base_url: "http://127.0.0.1:1/v1".to_string(),
            api_key: Some(crate::settings::Secret::new("sk-test")),
            api_version: Some("2024-02-01".to_string()),
            deployment: Some("dep".to_string()),
            organization: None,
            region: None,
            project: None,
            location: None,
            aws_access_key_id: None,
            aws_secret_access_key: None,
            aws_session_token: None,
        };
        OpenAiBackend::new(route, OpenRouterSettings::default(), Client::new())
    }

    fn request() -> ChatRequest {
        let mut request = ChatRequest::new(
            "gpt-4o-mini",
            vec![ChatMessage::system("sys"), ChatMessage::user("hello")],
        );
        request.temperature = Some(0.2);
        request.max_tokens = Some(1000);
        request
    }

    #[test]
    fn body_carries_messages_temperature_and_cap() {
        let body = backend(ProviderKind::OpenAi).body(&request());
        assert_eq!(body["model"], json!("gpt-4o-mini"));
        assert_eq!(body["messages"][0]["role"], json!("system"));
        assert_eq!(body["messages"][1]["content"], json!("hello"));
        let temperature = body["temperature"].as_f64().unwrap();
        assert!((temperature - 0.2).abs() < 1e-6, "{temperature}");
        assert_eq!(body["max_tokens"], json!(1000));
        assert!(body.get("stream").is_none());
    }

    #[test]
    fn images_become_content_parts() {
        let mut request = request();
        request.messages = vec![ChatMessage {
            role: Role::User,
            content: "look".to_string(),
            name: None,
            images: vec![ImagePart {
                mime: "image/png".to_string(),
                source: ImageSource::Base64("AAAA".to_string()),
            }],
        }];
        let body = backend(ProviderKind::OpenAi).body(&request);
        assert_eq!(body["messages"][0]["content"][0]["type"], json!("text"));
        assert_eq!(
            body["messages"][0]["content"][1]["image_url"]["url"],
            json!("data:image/png;base64,AAAA")
        );
    }

    #[test]
    fn azure_uses_the_deployment_path_and_api_version() {
        let backend = backend(ProviderKind::Azure);
        let endpoint = backend.endpoint(&request());
        assert_eq!(
            endpoint,
            "http://127.0.0.1:1/v1/openai/deployments/dep/chat/completions?api-version=2024-02-01"
        );
        // Azure addresses the deployment, not the model.
        assert!(backend.body(&request()).get("model").is_none());
    }

    #[test]
    fn azure_accepts_a_per_call_deployment() {
        let mut request = request();
        request.params = json!({"azure": {"deployment_id": "other", "api_version": "2025-01-01"}});
        let endpoint = backend(ProviderKind::Azure).endpoint(&request);
        assert!(endpoint.contains("/deployments/other/"));
        assert!(endpoint.ends_with("api-version=2025-01-01"));
    }

    #[test]
    fn gpt6_models_use_max_completion_tokens() {
        let backend = backend(ProviderKind::OpenAi);
        let mut request = request();
        request.model = "gpt-6.1-sol".to_string();
        let body = backend.body(&request);
        assert_eq!(body["max_completion_tokens"], json!(1000));
        assert!(body.get("max_tokens").is_none());
    }

    #[test]
    fn openrouter_adds_routing_and_reasoning_extras() {
        let route = Route {
            kind: ProviderKind::OpenRouter,
            requested_model: "z-ai/glm-5".to_string(),
            model: "z-ai/glm-5".to_string(),
            base_url: "http://127.0.0.1:1/v1".to_string(),
            api_key: Some(crate::settings::Secret::new("sk-router")),
            api_version: None,
            deployment: None,
            organization: None,
            region: None,
            project: None,
            location: None,
            aws_access_key_id: None,
            aws_secret_access_key: None,
            aws_session_token: None,
        };
        let openrouter = OpenRouterSettings {
            provider_only: vec!["z-ai".to_string()],
            reasoning_effort: Some("max".to_string()),
            max_tokens: 512,
            ..OpenRouterSettings::default()
        };
        let backend = OpenAiBackend::new(route, openrouter, Client::new());
        let mut request = request();
        request.model = "z-ai/glm-5".to_string();
        request.params = json!({"openrouter": {"route": "nitro"}});
        let body = backend.body(&request);
        assert_eq!(body["model"], json!("z-ai/glm-5:nitro"));
        assert_eq!(body["provider"]["only"], json!(["z-ai"]));
        assert_eq!(body["reasoning"]["effort"], json!("xhigh"));
        assert_eq!(body["max_tokens"], json!(512));
        assert_eq!(body["usage"]["include"], json!(true));
    }

    #[test]
    fn openrouter_disables_reasoning_on_none() {
        let route = Route {
            kind: ProviderKind::OpenRouter,
            requested_model: "z-ai/glm-5".to_string(),
            model: "z-ai/glm-5".to_string(),
            base_url: "http://127.0.0.1:1/v1".to_string(),
            api_key: None,
            api_version: None,
            deployment: None,
            organization: None,
            region: None,
            project: None,
            location: None,
            aws_access_key_id: None,
            aws_secret_access_key: None,
            aws_session_token: None,
        };
        let openrouter = OpenRouterSettings {
            reasoning_effort: Some("none".to_string()),
            reasoning_max_tokens: 900,
            ..OpenRouterSettings::default()
        };
        let backend = OpenAiBackend::new(route, openrouter, Client::new());
        let body = backend.body(&request());
        assert_eq!(body["reasoning"]["enabled"], json!(false));
        assert!(body["reasoning"].get("max_tokens").is_none());
    }

    #[test]
    fn headers_use_bearer_for_openai_and_api_key_for_azure() {
        let openai = backend(ProviderKind::OpenAi).headers(&request());
        assert!(openai.contains(&("Authorization".to_string(), "Bearer sk-test".to_string())));
        let azure = backend(ProviderKind::Azure).headers(&request());
        assert!(azure.contains(&("api-key".to_string(), "sk-test".to_string())));
        assert!(!azure.iter().any(|(name, _)| name == "Authorization"));
    }

    #[test]
    fn completion_payloads_fill_usage_and_cost() {
        let backend = backend(ProviderKind::OpenAi);
        let payload = json!({
            "model": "gpt-4o-mini-2024",
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5, "cost": 0.25}
        });
        let response = backend.parse_completion(&request(), &payload).unwrap();
        assert_eq!(response.content, "hi");
        assert_eq!(response.model, "gpt-4o-mini-2024");
        assert_eq!(response.usage.total_tokens, 5);
        assert_eq!(response.cost_usd, Some(0.25));
    }

    #[test]
    fn a_truncated_empty_answer_is_a_failure_but_a_normal_empty_one_is_malformed() {
        let backend = backend(ProviderKind::OpenAi);
        let truncated_payload = json!({
            "choices": [{"message": {"content": ""}, "finish_reason": "length"}]
        });
        let failure = backend.parse_completion(&request(), &truncated_payload).unwrap_err();
        assert!(failure.is_truncated());
        let empty = json!({"choices": [{"message": {"content": "   "}, "finish_reason": "stop"}]});
        let failure = backend.parse_completion(&request(), &empty).unwrap_err();
        assert_eq!(failure.error.kind, AiErrorKind::Malformed);
    }

    #[test]
    fn error_payloads_are_classified_and_redacted() {
        let backend = backend(ProviderKind::OpenAi);
        let payload = json!({"error": {"code": 401, "message": "bad key sk-test"}});
        let failure = backend.parse_completion(&request(), &payload).unwrap_err();
        assert_eq!(failure.error.kind, AiErrorKind::Auth);
        assert!(!failure.error.message.contains("sk-test"));
    }
}
