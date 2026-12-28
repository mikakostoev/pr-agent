//! Git providers and publishing for the Rust PR-Agent port.
//!
//! Implements the `GitProvider` port for the providers wave 1 needs, following
//! `pr_agent/git_providers/` at the repository root:
//!
//! * [`github`] — a hosted GitHub pull request over REST and GraphQL;
//! * [`plain_diff`] — a unified diff supplied through settings, with no hosting platform;
//! * [`local_git`] — the checkout the process is running in, compared against a branch.
//!
//! Everything else in `pr_agent/git_providers/` (GitLab, Bitbucket cloud and server, Azure
//! DevOps, Gitea, Gerrit, CodeCommit, the similar-issue providers) is wave 3.
//!
//! # Rules this crate keeps
//!
//! * A credential never reaches a log line, an error message, a URL or a fixture;
//!   [`redact::redact_credentials`] is applied where an error is built, and [`http::Token`]
//!   cannot print itself.
//! * A capability a provider does not implement is refused through
//!   [`pragent_core::ports::GitProvider::is_supported`] *and* fails loudly when called, so a
//!   command skips instead of publishing an empty result that looks like "no changes".
//! * An incomplete provider answer — GitHub's 3 000-file cap, a pull request that moved while it
//!   was listed — becomes [`pragent_core::PragentError::IncompleteFiles`] with the notice and
//!   marker the caller publishes, never a short file list.
//! * Timeouts and retries come from settings (`config.http_request_timeout`,
//!   `github.ratelimit_retries`); nothing sleeps for a hard-coded duration.
//!
//! # Where the port stops
//!
//! Three algorithms Python calls inline live in other crates and travel as traits:
//! [`github::provider::DiffRenderer`] (`pragent-diff`'s `load_large_diff`),
//! [`github::provider::InlineAnchorer`] (`find_line_number_of_relevant_line_in_file`) and
//! [`plain_diff::UnifiedDiffParser`] (`pragent-diff`'s diff parser). [`configure`] is the
//! repository-settings call site and takes `pragent-config`'s applier. Each default is a
//! documented no-op, so a provider is constructible without its peers and a wave-2 command can
//! inject them.

#![cfg_attr(test, allow(clippy::unwrap_used))]

pub mod configure;
pub mod factory;
pub mod github;
pub mod http;
pub mod identity;
pub mod local_git;
pub mod mentions;
pub mod messages;
pub mod plain_diff;
pub mod redact;
pub mod settings;
pub mod sink;

pub use configure::{RepoSettingsApplier, apply_repo_settings};
pub use factory::{ProviderDeps, ProviderKind, create_provider, detect_from_url, selected_provider};
pub use github::provider::{GitHubConfig, GitHubProvider};
pub use http::{ApiClient, HttpPolicy, Token};
pub use local_git::LocalGitProvider;
pub use messages::Messages;
pub use plain_diff::{PlainDiffProvider, UnifiedDiffParser};
pub use redact::redact_credentials;
pub use settings::StaticSettings;
pub use sink::{FileSink, MemorySink, StdoutSink, TextSink};
