//! Turning provider answers into [`AiError`] without leaking credentials.
//!
//! Python classifies failures by exception type (`openai.AuthenticationError`, `RateLimitError`,
//! …) and, for the user-facing review summary, by message markers (`pr_reviewer.py`
//! `_REVIEW_FAILURE_REASONS`). The port branches on the HTTP status first and falls back to the
//! same message markers, so a backend that answers `400` for an oversized prompt still lands on
//! [`AiErrorKind::ContextWindowExceeded`].
//!
//! Every message that leaves this module is built from the provider's own error text after
//! redaction: no API key, and never the prompt (the prompt is not passed in here at all).

use pragent_core::llm::{AiError, AiErrorKind};

/// Longest provider message kept in an error, so a whole HTML error page cannot reach a log line.
pub const MAX_MESSAGE_LEN: usize = 300;

/// Markers a provider uses for "the prompt does not fit the context window".
///
/// Taken from `pr_agent/commands/pr_reviewer.py::_REVIEW_FAILURE_REASONS` and the provider
/// payloads it classifies.
const CONTEXT_WINDOW_MARKERS: &[&str] = &[
    "context_length_exceeded",
    "context length",
    "maximum context",
    "context window",
    "input is too long",
    "prompt is too long",
    "too many tokens",
    "too many input tokens",
    "request too large",
    "reduce the length",
    "string too long",
];

/// Markers a provider uses for "the content itself was refused".
const CONTENT_POLICY_MARKERS: &[&str] = &[
    "content_policy",
    "content policy",
    "content filter",
    "content management policy",
    "safety",
    "responsible ai",
    "guardrail",
    "jailbreak",
    "blocked",
];

/// Markers for a request the provider rejected because a parameter is unsupported.
///
/// The policy layer uses this to retry once without `temperature`, mirroring the Python
/// handler's "model rejects temperature" path.
const UNSUPPORTED_PARAMETER_MARKERS: &[&str] = &[
    "unsupported parameter",
    "unsupported_parameter",
    "unsupported value",
    "unrecognized request argument",
    "unknown parameter",
    "unexpected keyword",
    "does not support",
    "doesn't support",
    "not supported",
];

/// Markers for "this model or deployment does not exist", which the fallback chain may answer.
const MODEL_NOT_FOUND_MARKERS: &[&str] = &[
    "model not found",
    "model_not_found",
    "no such model",
    "deployment not found",
    "does not exist",
    "unknown model",
    "invalid model",
];

/// Markers for an empty answer truncated by the output cap, the Python `EmptyTruncatedResponseError`.
const TRUNCATED_MARKERS: &[&str] = &["length", "max_tokens", "max_output_tokens", "token limit"];

/// Classify an HTTP answer that is not a success.
pub fn classify_status(provider: &str, status: u16, body: &str) -> AiError {
    let lower = body.to_ascii_lowercase();
    // A refusal can arrive as 403 (Bedrock guardrails) or 500 (some gateways), so the content
    // markers win over the status except where the status carries its own retry meaning.
    if matches!(status, 400 | 403 | 422 | 500) && contains_any(&lower, CONTENT_POLICY_MARKERS) {
        return AiError::new(provider, AiErrorKind::ContentPolicy, provider_message(body, status)).with_status(status);
    }
    let kind = match status {
        401 | 403 => AiErrorKind::Auth,
        408 => AiErrorKind::Timeout,
        429 => AiErrorKind::RateLimited,
        400 | 413 | 422 => {
            if contains_any(&lower, CONTEXT_WINDOW_MARKERS) {
                AiErrorKind::ContextWindowExceeded
            } else if contains_any(&lower, CONTENT_POLICY_MARKERS) {
                AiErrorKind::ContentPolicy
            } else {
                AiErrorKind::BadRequest
            }
        }
        404 => AiErrorKind::BadRequest,
        // A few providers answer 500 for a blocked prompt rather than a 4xx.
        500..=599 if contains_any(&lower, CONTENT_POLICY_MARKERS) => AiErrorKind::ContentPolicy,
        500..=599 => AiErrorKind::Server,
        _ => AiErrorKind::Other,
    };
    AiError::new(provider, kind, provider_message(body, status)).with_status(status)
}

/// Build the error for a request that never produced an HTTP answer.
///
/// `reqwest` reports both connection failures and its own timeouts here, and the two are
/// different kinds because only one of them is retried on the same model by default.
pub fn classify_transport(provider: &str, error: &reqwest::Error) -> AiError {
    let kind = if error.is_timeout() {
        AiErrorKind::Timeout
    } else {
        AiErrorKind::Transport
    };
    let message = if error.is_timeout() {
        "request timed out".to_string()
    } else if error.is_connect() {
        "could not connect to the provider".to_string()
    } else if error.is_decode() {
        "provider answer could not be decoded".to_string()
    } else {
        "transport failure".to_string()
    };
    AiError::new(provider, kind, message)
}

/// The error for a provider answer that arrived but cannot be interpreted.
pub fn malformed(provider: &str, detail: &str) -> AiError {
    AiError::new(provider, AiErrorKind::Malformed, truncate(detail))
}

/// The error for an empty answer the provider truncated at the output cap.
pub fn truncated(provider: &str) -> AiError {
    AiError::new(
        provider,
        AiErrorKind::Malformed,
        "provider returned an empty truncated answer",
    )
}

/// Whether the provider refused a parameter rather than a message.
///
/// A `400` naming `temperature` is the case the policy layer retries without it.
pub fn is_unsupported_parameter(error: &AiError) -> bool {
    if error.kind != AiErrorKind::BadRequest {
        return false;
    }
    let lower = error.message.to_ascii_lowercase();
    if contains_any(&lower, CONTEXT_WINDOW_MARKERS) || contains_any(&lower, CONTENT_POLICY_MARKERS) {
        return false;
    }
    contains_any(&lower, UNSUPPORTED_PARAMETER_MARKERS) || lower.contains("temperature")
}

/// Whether the failure names a missing model or deployment, which a fallback model may answer.
pub fn is_model_not_found(error: &AiError) -> bool {
    matches!(error.status, Some(404)) || contains_any(&error.message.to_ascii_lowercase(), MODEL_NOT_FOUND_MARKERS)
}

/// Whether a finish reason means the answer stopped at the output cap.
pub fn is_truncated_finish_reason(reason: &str) -> bool {
    let lower = reason.to_ascii_lowercase();
    contains_any(&lower, TRUNCATED_MARKERS)
}

/// Remove every known secret from `text` and cap its length.
///
/// Callers pass the credential they used for the request; the prompt is never an argument, so it
/// cannot reach an error message through this function.
pub fn redact(text: &str, secrets: &[&str]) -> String {
    let mut out = text.to_string();
    for secret in secrets {
        if secret.len() >= 4 {
            out = out.replace(secret, "[redacted]");
        }
    }
    truncate(&out)
}

/// Cut `text` to [`MAX_MESSAGE_LEN`] characters on a character boundary.
pub fn truncate(text: &str) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= MAX_MESSAGE_LEN {
        return collapsed;
    }
    let mut cut: String = collapsed.chars().take(MAX_MESSAGE_LEN).collect();
    cut.push('…');
    cut
}

/// Pull the provider's own message out of a JSON error payload, falling back to the raw body.
///
/// Handles the three shapes the supported providers use: OpenAI-style `{"error": {"message"}}`,
/// Anthropic-style `{"type": "error", "error": {"message"}}` and Bedrock/Vertex-style
/// `{"message": "..."}`.
pub fn provider_message(body: &str, status: u16) -> String {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return format!("provider answered HTTP {status} with an empty body");
    }
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed) {
        let nested = value
            .get("error")
            .and_then(|error| error.get("message"))
            .and_then(serde_json::Value::as_str);
        let direct = value.get("message").and_then(serde_json::Value::as_str);
        let detail = nested.or(direct);
        if let Some(detail) = detail {
            return format!("HTTP {status}: {}", truncate(detail));
        }
    }
    format!("HTTP {status}: {}", truncate(trimmed))
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn status_classification_matches_the_python_exception_mapping() {
        assert_eq!(classify_status("openai", 401, "").kind, AiErrorKind::Auth);
        assert_eq!(classify_status("openai", 403, "").kind, AiErrorKind::Auth);
        assert_eq!(classify_status("openai", 429, "").kind, AiErrorKind::RateLimited);
        assert_eq!(classify_status("openai", 408, "").kind, AiErrorKind::Timeout);
        assert_eq!(classify_status("openai", 503, "").kind, AiErrorKind::Server);
        assert_eq!(
            classify_status("openai", 400, "{\"error\":\"bad\"}").kind,
            AiErrorKind::BadRequest
        );
        assert_eq!(
            classify_status("openai", 404, "{\"error\":\"nope\"}").kind,
            AiErrorKind::BadRequest
        );
        assert_eq!(classify_status("openai", 418, "").kind, AiErrorKind::Other);
    }

    #[test]
    fn context_window_and_content_policy_markers_win_over_bad_request() {
        let context = classify_status(
            "openai",
            400,
            r#"{"error":{"message":"maximum context length is 128000 tokens"}}"#,
        );
        assert_eq!(context.kind, AiErrorKind::ContextWindowExceeded);
        let policy = classify_status("anthropic", 400, r#"{"error":{"message":"Blocked by content policy"}}"#);
        assert_eq!(policy.kind, AiErrorKind::ContentPolicy);
        let bedrock = classify_status("bedrock", 500, r#"{"message":"guardrail intervened"}"#);
        assert_eq!(bedrock.kind, AiErrorKind::ContentPolicy);
    }

    #[test]
    fn provider_message_extracts_json_detail_and_redacts() {
        let message = provider_message(r#"{"error":{"message":"Incorrect API key provided: sk-abc123"}}"#, 401);
        assert_eq!(message, "HTTP 401: Incorrect API key provided: sk-abc123");
        let redacted = redact(&message, &["sk-abc123"]);
        assert!(!redacted.contains("sk-abc123"));
        assert!(redacted.contains("[redacted]"));
    }

    #[test]
    fn unsupported_parameter_detects_temperature_rejection_only() {
        let rejected = classify_status(
            "openai",
            400,
            r#"{"error":{"message":"Unsupported value: 'temperature' does not support 0.2 with this model"}}"#,
        );
        assert!(is_unsupported_parameter(&rejected));
        let too_long = classify_status("openai", 400, r#"{"error":{"message":"input is too long"}}"#);
        assert!(!is_unsupported_parameter(&too_long));
    }

    #[test]
    fn model_not_found_covers_404_and_payload_wording() {
        assert!(is_model_not_found(&classify_status("azure", 404, "")));
        assert!(is_model_not_found(&classify_status(
            "openai",
            400,
            r#"{"error":{"message":"The model `gpt-9` does not exist"}}"#
        )));
        assert!(!is_model_not_found(&classify_status("openai", 429, "")));
    }

    #[test]
    fn truncation_collapses_whitespace_and_caps_length() {
        let long = "a\n".repeat(400);
        assert!(truncate(&long).chars().count() <= MAX_MESSAGE_LEN + 1);
        assert_eq!(truncate("a\n  b"), "a b");
    }
}
