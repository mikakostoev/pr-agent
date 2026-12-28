//! Model-call data types and failures.
//!
//! The shapes stay provider-neutral on purpose: `pragent-llm` implements
//! [`crate::ports::AiHandler`] for several backends, and provider-specific parameters travel in
//! [`ChatRequest::params`] rather than in a per-provider struct. Python's
//! `algo/ai_handlers/*` passes the same extras through `**kwargs` into LiteLLM.

use serde::{Deserialize, Serialize};

/// Who authored a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// System prompt.
    System,
    /// User prompt.
    User,
    /// Previous model answer.
    Assistant,
    /// Tool or function result.
    Tool,
}

impl Role {
    /// The wire name used by OpenAI-compatible APIs.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// Where an image part comes from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageSource {
    /// Fetch the image from a URL the caller already validated.
    Url(String),
    /// Raw base64 payload.
    Base64(String),
}

/// One image attached to a message, used by `/ask` with images.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImagePart {
    /// MIME type such as `image/png`.
    pub mime: String,
    /// Where the bytes come from.
    pub source: ImageSource,
}

/// One chat message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Who authored it.
    pub role: Role,
    /// Text content.
    pub content: String,
    /// Optional author name, used by provider-specific message shapes.
    pub name: Option<String>,
    /// Images attached to this message.
    pub images: Vec<ImagePart>,
}

impl ChatMessage {
    /// A plain text message without images.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            name: None,
            images: Vec::new(),
        }
    }

    /// A system message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content)
    }

    /// A user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }
}

/// One model call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatRequest {
    /// Model identifier as configured, for example `gpt-4o-mini`.
    pub model: String,
    /// Messages oldest first.
    pub messages: Vec<ChatMessage>,
    /// Sampling temperature, when the caller sets one.
    pub temperature: Option<f32>,
    /// Output token ceiling, when the caller sets one.
    pub max_tokens: Option<u32>,
    /// Whether the caller wants streamed deltas.
    pub stream: bool,
    /// Provider-specific extras: reasoning effort, cache control, guardrails, session id.
    pub params: serde_json::Value,
}

impl ChatRequest {
    /// A non-streaming request with no extras.
    pub fn new(model: impl Into<String>, messages: Vec<ChatMessage>) -> Self {
        Self {
            model: model.into(),
            messages,
            temperature: None,
            max_tokens: None,
            stream: false,
            params: serde_json::Value::Null,
        }
    }
}

/// Token accounting for one call, matching the fields the Python handlers log.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Usage {
    /// Prompt tokens.
    pub prompt_tokens: u32,
    /// Completion tokens.
    pub completion_tokens: u32,
    /// Total tokens as the provider reports them.
    pub total_tokens: u32,
}

/// One model answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatResponse {
    /// Answer text.
    pub content: String,
    /// Model that answered, which may differ from the requested one after a fallback.
    pub model: String,
    /// Token accounting.
    pub usage: Usage,
    /// Provider finish reason, when it reports one.
    pub finish_reason: Option<String>,
    /// Cost in USD when the provider or a local price table reports it.
    pub cost_usd: Option<f64>,
    /// Raw provider payload, kept for logging and parity fixtures.
    pub raw: serde_json::Value,
}

/// What kind of model failure this is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AiErrorKind {
    /// Credential missing, invalid or lacking access to the model.
    Auth,
    /// The provider rate-limited the call.
    RateLimited,
    /// The call timed out.
    Timeout,
    /// The prompt did not fit the model context window.
    ContextWindowExceeded,
    /// The provider rejected the content.
    ContentPolicy,
    /// The provider rejected the request.
    BadRequest,
    /// The provider returned a server error.
    Server,
    /// The request never reached the provider.
    Transport,
    /// The answer could not be parsed.
    Malformed,
    /// The configured provider or model is not supported by this build.
    Unsupported,
    /// Anything else.
    Other,
}

impl AiErrorKind {
    /// Whether retrying the same call can succeed.
    pub fn is_retryable(&self) -> bool {
        matches!(self, Self::RateLimited | Self::Timeout | Self::Server | Self::Transport)
    }
}

/// A model-call failure, carrying the provider and an optional HTTP status.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{provider}: {message}")]
pub struct AiError {
    /// Provider identifier, for example `openai` or `anthropic`.
    pub provider: String,
    /// What kind of failure this is.
    pub kind: AiErrorKind,
    /// HTTP status when the provider answered.
    pub status: Option<u16>,
    /// Message, already free of credentials and prompt content.
    pub message: String,
}

impl AiError {
    /// Build an error without an HTTP status.
    pub fn new(provider: impl Into<String>, kind: AiErrorKind, message: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            kind,
            status: None,
            message: message.into(),
        }
    }

    /// Attach the HTTP status the provider answered with.
    #[must_use]
    pub fn with_status(mut self, status: u16) -> Self {
        self.status = Some(status);
        self
    }

    /// Whether the retry loop should try again.
    pub fn is_retryable(&self) -> bool {
        self.kind.is_retryable()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retryable_kinds_match_python_retry_behaviour() {
        for kind in [
            AiErrorKind::RateLimited,
            AiErrorKind::Timeout,
            AiErrorKind::Server,
            AiErrorKind::Transport,
        ] {
            assert!(kind.is_retryable(), "{kind:?} should be retryable");
        }
        for kind in [
            AiErrorKind::Auth,
            AiErrorKind::ContextWindowExceeded,
            AiErrorKind::ContentPolicy,
            AiErrorKind::BadRequest,
            AiErrorKind::Malformed,
            AiErrorKind::Unsupported,
            AiErrorKind::Other,
        ] {
            assert!(!kind.is_retryable(), "{kind:?} should not be retryable");
        }
    }

    #[test]
    fn roles_use_wire_names() {
        assert_eq!(Role::System.as_str(), "system");
        assert_eq!(Role::Tool.as_str(), "tool");
    }

    #[test]
    fn request_defaults_are_not_streaming() {
        let request = ChatRequest::new("gpt-4o-mini", vec![ChatMessage::system("hello")]);
        assert!(!request.stream);
        assert!(request.temperature.is_none());
        assert_eq!(request.params, serde_json::Value::Null);
    }
}
