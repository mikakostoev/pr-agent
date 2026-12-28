//! Google Vertex AI.
//!
//! Behind the `vertex` feature. Two publisher routes share one host:
//!
//! - `publishers/google/models/<model>:generateContent` for Gemini models;
//! - `publishers/anthropic/models/<model>:rawPredict` for Claude models, which take the Anthropic
//!   Messages body.
//!
//! # Authentication
//!
//! Vertex authenticates with an OAuth 2.0 bearer token. The port takes the token from the settings
//! view (`VERTEXAI.ACCESS_TOKEN` / `GOOGLE_APPLICATION_TOKEN`, resolved by `pragent-config`) and
//! sends it as `Authorization: Bearer …`.
//!
//! The port does not mint a token from a service-account JSON itself: that needs RS256 signing,
//! and the workspace pins no RSA crate (the `jsonwebtoken` pin belongs to another crate). A host
//! that has a service-account file therefore resolves the token through its own ADC helper and
//! exposes the result through the settings key. Without a token the route fails with
//! [`AiErrorKind::Auth`](pragent_core::llm::AiErrorKind::Auth) rather than sending an anonymous
//! request.

use std::time::Duration;

use pragent_core::llm::{AiError, AiErrorKind, ChatRequest, ChatResponse, ImageSource, Role};
use reqwest::Client;
use serde_json::{Map, Value, json};

use crate::backend::{DeltaSink, ProviderKind, Route, execute, failure_from_response, with_extra_headers};
use crate::error::{classify_status, is_truncated_finish_reason, malformed, redact, truncated};
use crate::params::RequestParams;
use crate::policy::AttemptFailure;
use crate::settings::{Secret, VertexSettings};
use crate::usage;

/// The Vertex backend.
#[derive(Debug, Clone)]
pub struct VertexBackend {
    route: Route,
    client: Client,
}

/// Resolve the bearer token for a Vertex request.
///
/// Only the settings view is consulted; this function performs no file or network I/O, so it can
/// run on the request path without a blocking call.
pub fn resolve_access_token(settings: &VertexSettings) -> Result<Option<Secret>, AiError> {
    if let Some(token) = settings.access_token.clone().filter(|token| !token.is_empty()) {
        return Ok(Some(token));
    }
    if let Some(path) = &settings.credentials_path {
        return Err(AiError::new(
            "vertex",
            AiErrorKind::Auth,
            format!(
                "no Vertex access token: {path} is configured but a service-account token exchange \
                 needs RSA signing, which this build does not carry; expose a token as \
                 VERTEXAI.ACCESS_TOKEN"
            ),
        ));
    }
    Err(AiError::new(
        "vertex",
        AiErrorKind::Auth,
        "no Vertex access token and no service-account path: set VERTEXAI.ACCESS_TOKEN",
    ))
}

impl VertexBackend {
    /// Build the backend for a resolved route.
    pub fn new(route: Route, client: Client) -> Self {
        Self { route, client }
    }

    fn provider_name(&self) -> &'static str {
        ProviderKind::Vertex.as_str()
    }

    fn project(&self, request: &ChatRequest) -> Option<String> {
        RequestParams::new(&request.params)
            .str("vertex.project")
            .map(str::to_string)
            .or_else(|| self.route.project.clone())
    }

    fn location(&self, request: &ChatRequest) -> Option<String> {
        RequestParams::new(&request.params)
            .str("vertex.location")
            .map(str::to_string)
            .or_else(|| self.route.location.clone())
    }

    fn is_claude(&self) -> bool {
        crate::model::is_claude_model(&self.route.model)
    }

    fn endpoint(&self, request: &ChatRequest) -> Result<String, AiError> {
        let project = self.project(request).ok_or_else(|| {
            AiError::new(
                self.provider_name(),
                AiErrorKind::Auth,
                "vertex project is not configured",
            )
        })?;
        let location = self.location(request).ok_or_else(|| {
            AiError::new(
                self.provider_name(),
                AiErrorKind::Auth,
                "vertex location is not configured",
            )
        })?;
        let base = RequestParams::new(&request.params)
            .str("vertex.endpoint")
            .map(str::to_string)
            .unwrap_or_else(|| {
                if self.route.base_url.is_empty() {
                    format!("https://{location}-aiplatform.googleapis.com")
                } else {
                    self.route.base_url.clone()
                }
            });
        let (publisher, action) = if self.is_claude() {
            ("anthropic", "rawPredict")
        } else {
            ("google", "generateContent")
        };
        Ok(format!(
            "{}/v1/projects/{project}/locations/{location}/publishers/{publisher}/models/{}:{action}",
            base.trim_end_matches('/'),
            self.route.model
        ))
    }

    /// Build the request body for the publisher route.
    pub fn body(&self, request: &ChatRequest) -> Result<Value, AiError> {
        let params = RequestParams::new(&request.params);
        if self.is_claude() {
            let max_tokens = request.max_tokens.ok_or_else(|| {
                AiError::new(
                    self.provider_name(),
                    AiErrorKind::BadRequest,
                    "Vertex Claude requires max_tokens",
                )
            })?;
            let mut system = Vec::new();
            let mut messages = Vec::new();
            for message in &request.messages {
                if message.role == Role::System {
                    system.push(message.content.clone());
                    continue;
                }
                let role = if message.role == Role::Assistant {
                    "assistant"
                } else {
                    "user"
                };
                messages.push(json!({"role": role, "content": message.content}));
            }
            if messages.is_empty() {
                return Err(AiError::new(
                    self.provider_name(),
                    AiErrorKind::BadRequest,
                    "Vertex Claude requires at least one non-system message",
                ));
            }
            let mut body = Map::new();
            body.insert("anthropic_version".to_string(), json!("vertex-2023-10-16"));
            body.insert("max_tokens".to_string(), json!(max_tokens));
            body.insert("messages".to_string(), Value::Array(messages));
            if !system.is_empty() {
                body.insert("system".to_string(), json!(system.join("\n\n")));
            }
            if let Some(temperature) = request.temperature {
                body.insert("temperature".to_string(), json!(temperature));
            }
            if let Some(thinking) = params.thinking("anthropic") {
                body.insert("thinking".to_string(), thinking.clone());
            }
            if let Some(extra) = params.get("extra_body").and_then(Value::as_object) {
                body.extend(extra.clone());
            }
            return Ok(Value::Object(body));
        }

        let mut system = Vec::new();
        let mut contents = Vec::new();
        for message in &request.messages {
            if message.role == Role::System {
                system.push(json!({"text": message.content}));
                continue;
            }
            let role = if message.role == Role::Assistant {
                "model"
            } else {
                "user"
            };
            let mut parts = Vec::new();
            if !message.content.is_empty() {
                parts.push(json!({"text": message.content}));
            }
            for image in &message.images {
                match &image.source {
                    ImageSource::Base64(data) => parts.push(json!({
                        "inlineData": {"mimeType": image.mime, "data": data}
                    })),
                    ImageSource::Url(url) => parts.push(json!({"text": format!("[{url}]")})),
                }
            }
            contents.push(json!({"role": role, "parts": parts}));
        }
        if contents.is_empty() {
            return Err(AiError::new(
                self.provider_name(),
                AiErrorKind::BadRequest,
                "Vertex requires at least one non-system message",
            ));
        }
        let mut body = Map::new();
        body.insert("contents".to_string(), Value::Array(contents));
        if !system.is_empty() {
            body.insert("systemInstruction".to_string(), json!({"parts": system}));
        }
        let mut generation = Map::new();
        if let Some(max_tokens) = request.max_tokens {
            generation.insert("maxOutputTokens".to_string(), json!(max_tokens));
        }
        if let Some(temperature) = request.temperature {
            generation.insert("temperature".to_string(), json!(temperature));
        }
        if !generation.is_empty() {
            body.insert("generationConfig".to_string(), Value::Object(generation));
        }
        if let Some(extra) = params.get("extra_body").and_then(Value::as_object) {
            body.extend(extra.clone());
        }
        Ok(Value::Object(body))
    }

    fn parse_answer(&self, request: &ChatRequest, payload: &Value) -> Result<ChatResponse, AttemptFailure> {
        if let Some(error) = payload.get("error").filter(|error| !error.is_null()) {
            let message = error.get("message").and_then(Value::as_str).unwrap_or("provider error");
            let status = error
                .get("code")
                .and_then(Value::as_u64)
                .and_then(|code| u16::try_from(code).ok());
            let mut classified = classify_status(self.provider_name(), status.unwrap_or(400), message);
            classified.message = redact(&classified.message, &self.route.secrets());
            return Err(AttemptFailure::new(classified));
        }
        if self.is_claude() {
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
            let content = check_answer(self.provider_name(), content, stop_reason.as_deref())?;
            return Ok(ChatResponse {
                content,
                model: request.model.clone(),
                usage: usage::from_anthropic(payload),
                finish_reason: stop_reason,
                cost_usd: None,
                raw: payload.clone(),
            });
        }
        let candidate = payload.get("candidates").and_then(|candidates| candidates.get(0));
        let content = candidate
            .and_then(|candidate| candidate.get("content"))
            .and_then(|content| content.get("parts"))
            .and_then(Value::as_array)
            .map(|parts| {
                parts
                    .iter()
                    .filter_map(|part| part.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default();
        let finish_reason = candidate
            .and_then(|candidate| candidate.get("finishReason"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let content = check_answer(self.provider_name(), content, finish_reason.as_deref())?;
        Ok(ChatResponse {
            content,
            model: request.model.clone(),
            usage: usage::from_vertex(payload),
            finish_reason,
            cost_usd: None,
            raw: payload.clone(),
        })
    }
}

#[async_trait::async_trait]
impl crate::backend::Backend for VertexBackend {
    fn provider(&self) -> &'static str {
        self.provider_name()
    }

    fn supports_streaming(&self) -> bool {
        false
    }

    async fn send(&self, request: &ChatRequest, _sink: Option<DeltaSink<'_>>) -> Result<ChatResponse, AttemptFailure> {
        let endpoint = self.endpoint(request).map_err(AttemptFailure::new)?;
        let body = self.body(request).map_err(AttemptFailure::new)?;
        let token = RequestParams::new(&request.params)
            .str("vertex.access_token")
            .map(Secret::new)
            .or_else(|| self.route.api_key.clone())
            .ok_or_else(|| {
                AttemptFailure::new(AiError::new(
                    self.provider_name(),
                    AiErrorKind::Auth,
                    "no Vertex access token: set VERTEXAI.ACCESS_TOKEN",
                ))
            })?;
        let mut builder = self
            .client
            .post(&endpoint)
            .header("Authorization", format!("Bearer {}", token.expose()))
            .json(&body);
        builder = with_extra_headers(builder, request);
        let timeout = Duration::from_secs(
            RequestParams::new(&request.params)
                .u32("timeout_seconds")
                .filter(|seconds| *seconds > 0)
                .map_or(600, u64::from),
        );
        let response = execute(self.provider_name(), builder, timeout).await?;
        if !response.status().is_success() {
            return Err(failure_from_response(self.provider_name(), response, &self.route.secrets()).await);
        }
        let payload: Value = response.json().await.map_err(|error| {
            AttemptFailure::new(malformed(
                self.provider_name(),
                &format!("answer could not be decoded as JSON: {error}"),
            ))
        })?;
        self.parse_answer(request, &payload)
    }
}

fn check_answer(provider: &str, content: String, finish_reason: Option<&str>) -> Result<String, AttemptFailure> {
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

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use pragent_core::llm::ChatMessage;
    use serde_json::json;

    use super::*;

    fn backend(model: &str) -> VertexBackend {
        let route = Route {
            kind: ProviderKind::Vertex,
            requested_model: model.to_string(),
            model: model.to_string(),
            base_url: String::new(),
            api_key: Some(Secret::new("ya29.token")),
            api_version: None,
            deployment: None,
            organization: None,
            region: None,
            project: Some("proj".to_string()),
            location: Some("us-central1".to_string()),
            aws_access_key_id: None,
            aws_secret_access_key: None,
            aws_session_token: None,
        };
        VertexBackend::new(route, Client::new())
    }

    fn request(model: &str) -> ChatRequest {
        let mut request = ChatRequest::new(model, vec![ChatMessage::system("sys"), ChatMessage::user("hi")]);
        request.max_tokens = Some(512);
        request.temperature = Some(0.3);
        request
    }

    #[test]
    fn gemini_routes_use_generate_content() {
        let backend = backend("gemini-2.5-pro");
        assert_eq!(
            backend.endpoint(&request("gemini-2.5-pro")).unwrap(),
            "https://us-central1-aiplatform.googleapis.com/v1/projects/proj/locations/us-central1/publishers/google/models/gemini-2.5-pro:generateContent"
        );
        let body = backend.body(&request("gemini-2.5-pro")).unwrap();
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], json!("sys"));
        assert_eq!(body["contents"][0]["role"], json!("user"));
        assert_eq!(body["generationConfig"]["maxOutputTokens"], json!(512));
    }

    #[test]
    fn claude_routes_use_raw_predict_and_require_max_tokens() {
        let backend = backend("claude-sonnet-4-6");
        assert!(
            backend
                .endpoint(&request("claude-sonnet-4-6"))
                .unwrap()
                .ends_with(":rawPredict")
        );
        let body = backend.body(&request("claude-sonnet-4-6")).unwrap();
        assert_eq!(body["anthropic_version"], json!("vertex-2023-10-16"));
        assert_eq!(body["system"], json!("sys"));
        let mut missing = request("claude-sonnet-4-6");
        missing.max_tokens = None;
        assert_eq!(backend.body(&missing).unwrap_err().kind, AiErrorKind::BadRequest);
    }

    #[test]
    fn gemini_answers_are_parsed_with_usage() {
        let payload = json!({
            "candidates": [{"content": {"parts": [{"text": "hello"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5}
        });
        let response = backend("gemini-2.5-pro")
            .parse_answer(&request("gemini-2.5-pro"), &payload)
            .unwrap();
        assert_eq!(response.content, "hello");
        assert_eq!(response.usage.total_tokens, 5);
        assert!(response.cost_usd.is_none());
    }

    #[test]
    fn claude_answers_are_parsed_with_cached_usage() {
        let payload = json!({
            "content": [{"type": "text", "text": "hi"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 4, "cache_read_input_tokens": 20, "output_tokens": 1}
        });
        let response = backend("claude-sonnet-4-6")
            .parse_answer(&request("claude-sonnet-4-6"), &payload)
            .unwrap();
        assert_eq!(response.content, "hi");
        assert_eq!(response.usage.prompt_tokens, 24);
    }

    #[test]
    fn error_payloads_are_classified() {
        let payload = json!({"error": {"code": 429, "message": "quota exceeded"}});
        let failure = backend("gemini-2.5-pro")
            .parse_answer(&request("gemini-2.5-pro"), &payload)
            .unwrap_err();
        assert_eq!(failure.error.kind, AiErrorKind::RateLimited);
    }

    #[test]
    fn a_missing_token_is_an_auth_error_naming_the_setting() {
        let settings = VertexSettings {
            credentials_path: Some("/tmp/sa.json".to_string()),
            ..VertexSettings::default()
        };
        let error = resolve_access_token(&settings).unwrap_err();
        assert_eq!(error.kind, AiErrorKind::Auth);
        assert!(error.message.contains("VERTEXAI.ACCESS_TOKEN"));
        let with_token = VertexSettings {
            access_token: Some(Secret::new("t")),
            ..VertexSettings::default()
        };
        assert_eq!(resolve_access_token(&with_token).unwrap().unwrap().expose(), "t");
    }
}
