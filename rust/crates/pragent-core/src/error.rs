//! Error vocabulary shared by every crate.
//!
//! Libraries return [`PragentError`]; `anyhow` is reserved for the binary and `xtask`. Variants
//! name *what failed*, never which crate raised them, so a caller can branch without knowing
//! the implementation.

use crate::{capability::Capability, llm::AiError};

/// Shorthand for a fallible library operation.
pub type Result<T, E = PragentError> = std::result::Result<T, E>;

/// The bot display name substituted into provider notices, matching Python's default.
pub const DEFAULT_BOT_NAME: &str = "PR-Agent";

/// Everything a library call can fail with.
#[derive(Debug, thiserror::Error)]
pub enum PragentError {
    /// A setting is missing, malformed or not allowed in this context.
    #[error("configuration error: {0}")]
    Config(String),
    /// A unified diff could not be parsed, split or rebuilt.
    #[error("diff error: {0}")]
    Diff(String),
    /// A prompt could not be rendered or a model answer could not be parsed.
    #[error("prompt error: {0}")]
    Prompt(String),
    /// Token counting or budget fitting failed.
    #[error("token error: {0}")]
    Token(String),
    /// A model call failed.
    #[error(transparent)]
    Ai(#[from] AiError),
    /// A git provider call failed.
    #[error(transparent)]
    Provider(#[from] ProviderError),
    /// The provider returned an incomplete changed-file set and published a notice about it.
    #[error(transparent)]
    IncompleteFiles(#[from] IncompleteFilesError),
    /// The provider does not implement a capability the caller asked for.
    #[error("provider does not support capability {capability}")]
    Unsupported {
        /// The capability that is refused.
        capability: Capability,
    },
    /// The file no longer matches the snapshot a replacement was prepared from.
    #[error("file changed since it was read: {path}")]
    ConcurrentFileUpdate {
        /// The path that changed.
        path: String,
    },
    /// A request-scoped value was read outside a request.
    #[error("no request context in scope")]
    MissingRequestContext,
    /// Local file system failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON encode or decode failure.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

/// The `kind` a caller branches on; the HTTP status is diagnostic data only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderErrorKind {
    /// The provider has not finished preparing the resource (for example diff refs).
    NotReady,
    /// The resource does not exist or is not visible to the credential.
    NotFound,
    /// The credential is missing, expired or lacks a scope.
    Auth,
    /// The provider rate-limited the request.
    RateLimited,
    /// The provider returned a server error.
    Server,
    /// The request never reached the provider, or the connection dropped.
    Transport,
    /// The provider answered with an incomplete payload the caller must not treat as empty.
    Incomplete,
    /// The provider answered with a payload that cannot be interpreted.
    Malformed,
    /// Anything else the provider reported.
    Other,
}

/// A provider failure, keeping provider and status for the log line.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{provider}: {message}")]
pub struct ProviderError {
    /// Provider identifier, for example `github` or `gitlab`.
    pub provider: String,
    /// What kind of failure this is.
    pub kind: ProviderErrorKind,
    /// HTTP status when the provider answered.
    pub status: Option<u16>,
    /// Human-readable message, already free of credentials.
    pub message: String,
}

impl ProviderError {
    /// Build an error without an HTTP status.
    pub fn new(provider: impl Into<String>, kind: ProviderErrorKind, message: impl Into<String>) -> Self {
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
}

/// The notice a provider publishes when it cannot trust its changed-file set.
///
/// Python raises `IncompleteProviderPullRequestFilesError` with a rendered `notice` and a
/// hidden `notice_marker`; both travel here so the caller can publish exactly one notice and
/// still fail the command.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{notice}")]
pub struct IncompleteFilesError {
    /// Provider identifier, for example `github`.
    pub provider: String,
    /// The rendered comment body.
    pub notice: String,
    /// The hidden marker used to detect an already-published notice.
    pub notice_marker: String,
}

impl IncompleteFilesError {
    /// Build from an already-rendered notice.
    pub fn new(provider: impl Into<String>, notice: impl Into<String>, notice_marker: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            notice: notice.into(),
            notice_marker: notice_marker.into(),
        }
    }

    /// Render Python's `notice_template` by substituting `{bot_name}`.
    ///
    /// Python stores the template on the exception class and formats it with the configured bot
    /// name; this keeps the same contract without a class hierarchy.
    pub fn from_template(
        provider: impl Into<String>,
        template: &str,
        notice_marker: impl Into<String>,
        bot_name: &str,
    ) -> Self {
        Self::new(provider, template.replace("{bot_name}", bot_name), notice_marker)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::AiErrorKind;

    #[test]
    fn provider_error_keeps_status() {
        let error = ProviderError::new("github", ProviderErrorKind::RateLimited, "slow down").with_status(429);
        assert_eq!(error.status, Some(429));
        assert_eq!(error.to_string(), "github: slow down");
    }

    #[test]
    fn incomplete_files_notice_substitutes_bot_name() {
        let error = IncompleteFilesError::from_template(
            "github",
            "## {bot_name} command was not run",
            "<!-- marker -->",
            DEFAULT_BOT_NAME,
        );
        assert_eq!(error.notice, "## PR-Agent command was not run");
        assert_eq!(error.notice_marker, "<!-- marker -->");
    }

    #[test]
    fn unsupported_capability_is_nameable() {
        let error = PragentError::Unsupported {
            capability: Capability::GfmMarkdown,
        };
        assert_eq!(error.to_string(), "provider does not support capability gfm_markdown");
    }

    #[test]
    fn ai_errors_convert_into_the_shared_error() {
        let ai = AiError::new("openai", AiErrorKind::Timeout, "no answer");
        let error: PragentError = ai.into();
        assert!(matches!(error, PragentError::Ai(_)));
    }
}
