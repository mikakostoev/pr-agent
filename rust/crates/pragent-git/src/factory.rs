//! Provider selection, mirroring `pr_agent/git_providers/__init__.py`.
//!
//! Python keeps a lazy registry of provider ids and a factory that reads
//! `config.git_provider`, then lets loaded diff content force `plain-diff`. The port keeps the
//! same two rules and adds one: an id the registry knows but this wave does not implement fails
//! with a clear [`PragentError::Unsupported`] instead of "unknown provider", so an operator can
//! tell a missing port from a typo.

use std::sync::Arc;

use pragent_core::ports::SettingsView;
use pragent_core::ports::git::GitProvider;
use pragent_core::{Capability, PragentError, Result};

use crate::github::provider::{DiffRenderer, FileFilter, GitHubProvider, InlineAnchorer};
use crate::http::Token;
use crate::local_git::LocalGitProvider;
use crate::messages::Messages;
use crate::plain_diff::{NoDiffParser, PlainDiffProvider, UnifiedDiffParser};
use crate::settings::StaticSettings;
use crate::sink::{NullSink, TextSink};

/// The providers this wave implements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderKind {
    /// A hosted GitHub pull request.
    GitHub,
    /// A unified diff supplied through settings.
    PlainDiff,
    /// A local checkout compared against a branch.
    Local,
}

impl ProviderKind {
    /// The id `config.git_provider` uses.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::GitHub => "github",
            Self::PlainDiff => "plain-diff",
            Self::Local => "local",
        }
    }

    /// The provider ids the Python registry knows but this wave does not implement.
    ///
    /// Kept by name so the error names the provider the operator asked for.
    pub const DEFERRED: [&'static str; 7] = [
        "gitlab",
        "bitbucket",
        "bitbucket_server",
        "azure",
        "codecommit",
        "gerrit",
        "gitea",
    ];

    /// Parse a configured provider id.
    pub fn parse(id: &str) -> Option<Self> {
        match id {
            "github" => Some(Self::GitHub),
            "plain-diff" => Some(Self::PlainDiff),
            "local" => Some(Self::Local),
            _ => None,
        }
    }
}

/// The provider id the settings select, applying Python's plain-diff override.
///
/// `get_git_provider` (`git_providers/__init__.py:159-180`) reads `config.git_provider`, then
/// forces `plain-diff` whenever `plain_diff.content` is loaded: a repository config must not be
/// able to route a run with a supplied patch to a hosted provider.
pub fn selected_provider_id(settings: &dyn SettingsView) -> Result<String> {
    let configured = settings
        .get_str("config.git_provider")
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| {
            PragentError::Config("git_provider is a required attribute in the configuration file".to_owned())
        })?;
    if settings
        .get_str("plain_diff.content")
        .is_some_and(|content| !content.trim().is_empty())
    {
        return Ok("plain-diff".to_owned());
    }
    Ok(configured)
}

/// The provider the settings select.
pub fn selected_provider(settings: &dyn SettingsView) -> Result<ProviderKind> {
    let id = selected_provider_id(settings)?;
    if let Some(kind) = ProviderKind::parse(&id) {
        return Ok(kind);
    }
    if ProviderKind::DEFERRED.contains(&id.as_str()) {
        return Err(PragentError::Unsupported {
            capability: Capability::Other(format!("git_provider:{id}")),
        });
    }
    Err(PragentError::Config(format!("Unknown git provider: {id}")))
}

/// Recognise the provider a URL belongs to, for the CLI's `--pr_url` handling.
///
/// A GitHub URL is a github.com page, an `api.github.com` path, a GHES `/api/v3` path, or a
/// `<subdomain>.ghe.com` host. A filesystem path is the local provider.
pub fn detect_from_url(url: &str) -> Option<ProviderKind> {
    if url.is_empty() {
        return None;
    }
    if let Ok(parsed) = url::Url::parse(url) {
        if !matches!(parsed.scheme(), "http" | "https") {
            return None;
        }
        let host = parsed.host_str().unwrap_or_default();
        let is_github = host == "github.com"
            || host == "api.github.com"
            || host.ends_with(".ghe.com")
            || host.starts_with("github.")
            || parsed.path().starts_with("/api/v3/");
        return is_github.then_some(ProviderKind::GitHub);
    }
    if std::path::Path::new(url).exists() {
        return Some(ProviderKind::Local);
    }
    None
}

/// Everything a provider needs from the rest of the system.
///
/// The defaults make a provider constructible in a test: no parser, no output sink and no
/// credential. A real run fills them in from `pragent-config`, the CLI and `pragent-diff`.
pub struct ProviderDeps {
    /// Host credential; empty for the providers that need none.
    pub token: Token,
    /// i18n messages.
    pub messages: Messages,
    /// Diff parser for `plain-diff`.
    pub parser: Arc<dyn UnifiedDiffParser>,
    /// Output channel for `plain-diff`.
    pub sink: Arc<dyn TextSink>,
    /// Patch renderer for GitHub, when `pragent-diff` supplies one.
    pub renderer: Option<Arc<dyn DiffRenderer>>,
    /// Inline anchor resolver for GitHub.
    pub anchorer: Option<Arc<dyn InlineAnchorer>>,
    /// Ignore-rule filter for GitHub.
    pub filter: Option<Arc<dyn FileFilter>>,
}

impl Default for ProviderDeps {
    fn default() -> Self {
        Self {
            token: Token::new(String::new()),
            messages: Messages::english(),
            parser: Arc::new(NoDiffParser),
            sink: Arc::new(NullSink),
            renderer: None,
            anchorer: None,
            filter: None,
        }
    }
}

impl std::fmt::Debug for ProviderDeps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderDeps")
            .field("token", &self.token)
            .field("messages", &self.messages)
            .finish_non_exhaustive()
    }
}

/// Build the provider `settings` select.
///
/// `pr_url` is the pull-request URL for GitHub, the ignored sentinel for `plain-diff`, and the
/// target branch for `local` — the same argument each Python constructor takes.
pub fn create_provider(
    pr_url: &str,
    settings: Arc<dyn SettingsView>,
    deps: ProviderDeps,
) -> Result<Box<dyn GitProvider>> {
    match selected_provider(settings.as_ref())? {
        ProviderKind::GitHub => {
            if deps.token.is_empty() {
                return Err(PragentError::Config(
                    "GitHub token is required when using user deployment. See: \
                     https://docs.pr-agent.ai/installation/locally/#run-from-source"
                        .to_owned(),
                ));
            }
            let mut provider = GitHubProvider::from_pr_url(pr_url, settings, deps.token)?
                .with_renderer_opt(deps.renderer)
                .with_anchorer_opt(deps.anchorer)
                .with_messages(deps.messages);
            if let Some(filter) = deps.filter {
                provider = provider.with_filter(filter);
            }
            Ok(Box::new(provider))
        }
        ProviderKind::PlainDiff => Ok(Box::new(PlainDiffProvider::new(settings, deps.parser, deps.sink))),
        ProviderKind::Local => {
            let repo_path = settings
                .get_str("local.repo_path")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
            Ok(Box::new(LocalGitProvider::open(settings, repo_path, pr_url)?))
        }
    }
}

/// A settings view with nothing in it, for a caller that wants the defaults.
pub fn empty_settings() -> Arc<dyn SettingsView> {
    Arc::new(StaticSettings::new())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::settings::StaticSettings;

    fn settings(id: &str) -> StaticSettings {
        StaticSettings::new().with_str("config.git_provider", id)
    }

    #[test]
    fn the_configured_provider_is_selected() {
        assert_eq!(selected_provider(&settings("github")).unwrap(), ProviderKind::GitHub);
        assert_eq!(
            selected_provider(&settings("plain-diff")).unwrap(),
            ProviderKind::PlainDiff
        );
        assert_eq!(selected_provider(&settings("local")).unwrap(), ProviderKind::Local);
    }

    #[test]
    fn loaded_diff_content_forces_plain_diff() {
        let settings = settings("github").with_str("plain_diff.content", "@@ -1 +1 @@");
        assert_eq!(selected_provider_id(&settings).unwrap(), "plain-diff");
    }

    #[test]
    fn a_deferred_provider_is_refused_by_name() {
        let error = selected_provider(&settings("gitlab")).unwrap_err();
        let PragentError::Unsupported { capability } = error else {
            panic!("expected an unsupported provider");
        };
        assert_eq!(capability.as_str(), "git_provider:gitlab");
    }

    #[test]
    fn an_unknown_provider_is_a_configuration_error() {
        let error = selected_provider(&settings("bitbucket-cloud")).unwrap_err();
        assert!(matches!(error, PragentError::Config(_)), "{error}");
    }

    #[test]
    fn a_missing_provider_setting_is_reported_like_python() {
        let error = selected_provider(&StaticSettings::new()).unwrap_err();
        assert!(matches!(error, PragentError::Config(message) if message.contains("required")));
    }

    #[test]
    fn urls_are_detected() {
        assert_eq!(
            detect_from_url("https://github.com/org/repo/pull/1"),
            Some(ProviderKind::GitHub)
        );
        assert_eq!(
            detect_from_url("https://api.github.com/repos/org/repo/pulls/1"),
            Some(ProviderKind::GitHub)
        );
        assert_eq!(
            detect_from_url("https://ghe.example.com/api/v3/repos/o/r/pulls/1"),
            Some(ProviderKind::GitHub)
        );
        assert_eq!(detect_from_url("https://gitlab.com/o/r/-/merge_requests/1"), None);
        assert_eq!(detect_from_url(""), None);
    }

    #[test]
    fn github_without_a_token_is_refused_before_any_request() {
        let outcome = create_provider(
            "https://github.com/org/repo/pull/1",
            Arc::new(settings("github")),
            ProviderDeps::default(),
        );
        let error = match outcome {
            Ok(_) => panic!("creating a provider without a token must fail"),
            Err(error) => error,
        };
        assert!(matches!(error, PragentError::Config(message) if message.contains("token is required")));
    }
}
