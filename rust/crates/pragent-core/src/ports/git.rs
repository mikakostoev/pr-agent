//! The git-provider port.
//!
//! Python's `GitProvider` is one 1 651-line base class with 132 methods; the port keeps the
//! names and semantics but narrows the frozen surface to the M1 commands (`review`, `describe`,
//! `ask`, `generate_labels`, `config`, `help`) plus the pieces `/describe` and `/review` publish
//! through. Later waves extend the trait:
//!
//! * a provider may add its own inherent methods freely;
//! * the shared trait gains a method **with a default implementation** (Python's base class
//!   already no-ops several of these, so the default mirrors it);
//! * a required method may only be added by the `pragent-core` owner between waves.
//!
//! Every method is `&self`: one provider instance serves one command invocation, and the
//! incremental-review bookkeeping that mutates in Python travel through [`GitProvider::prepare`]
//! before the provider is used.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::str::FromStr;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::capability::Capability;
use crate::error::{PragentError, Result};
use crate::types::{FilePatchInfo, IncrementalPr};

/// A provider-owned comment identifier, rendered as a string so every provider can use it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CommentId(String);

impl CommentId {
    /// Wrap a provider identifier.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// The provider identifier.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for CommentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for CommentId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl From<String> for CommentId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<u64> for CommentId {
    fn from(value: u64) -> Self {
        Self(value.to_string())
    }
}

/// A provider-owned reaction identifier.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ReactionId(String);

impl ReactionId {
    /// Wrap a provider identifier.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// The provider identifier.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The reactions the Python tree adds and removes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reaction {
    /// `+1`.
    ThumbsUp,
    /// `-1`.
    ThumbsDown,
    /// `laugh`.
    Laugh,
    /// `confused`.
    Confused,
    /// `heart`.
    Heart,
    /// `hooray`.
    Hooray,
    /// `rocket`.
    Rocket,
    /// `eyes`, used as the "working on it" reaction.
    Eyes,
}

impl Reaction {
    /// The wire name the provider APIs expect.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ThumbsUp => "+1",
            Self::ThumbsDown => "-1",
            Self::Laugh => "laugh",
            Self::Confused => "confused",
            Self::Heart => "heart",
            Self::Hooray => "hooray",
            Self::Rocket => "rocket",
            Self::Eyes => "eyes",
        }
    }
}

impl FromStr for Reaction {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "+1" => Ok(Self::ThumbsUp),
            "-1" => Ok(Self::ThumbsDown),
            "laugh" => Ok(Self::Laugh),
            "confused" => Ok(Self::Confused),
            "heart" => Ok(Self::Heart),
            "hooray" => Ok(Self::Hooray),
            "rocket" => Ok(Self::Rocket),
            "eyes" => Ok(Self::Eyes),
            other => Err(format!("unknown reaction {other}")),
        }
    }
}

/// How to publish a top-level comment, mirroring `publish_comment(..., is_temporary)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CommentOptions {
    /// Publish as a temporary comment that a later step replaces.
    pub temporary: bool,
}

impl CommentOptions {
    /// A permanent comment.
    pub fn permanent() -> Self {
        Self::default()
    }

    /// A temporary comment.
    pub fn temporary() -> Self {
        Self { temporary: true }
    }
}

/// One inline comment, mirroring `publish_inline_comment(body, relevant_file, relevant_line_in_file)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineComment {
    /// File the comment anchors to.
    pub file: String,
    /// The anchor Python calls `relevant_line_in_file`: a line number, or a code snippet that
    /// the provider resolves to a line.
    pub line_in_file: String,
    /// Comment body.
    pub body: String,
    /// The suggestion the comment was derived from, when the caller has one.
    pub original_suggestion: Option<String>,
}

/// Arguments of [`GitProvider::publish_persistent_comment`], mirroring the Python signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistentCommentOptions {
    /// Header the first version of the comment carries.
    pub initial_header: String,
    /// Whether the header is rewritten to point at the latest commit on update.
    pub update_header: bool,
    /// Command name used in the update notice, for example `review`.
    pub name: String,
    /// Whether to publish the "updated to latest commit" notice.
    pub final_update_message: bool,
    /// Whether to publish as a review thread rather than an issue comment.
    pub as_thread: bool,
    /// Hidden identity marker used to find the comment again.
    pub identity_marker: Option<String>,
    /// Marker older versions of the bot wrote.
    pub legacy_initial_header: Option<String>,
    /// Whether the found comment must be verified as bot-authored before it is edited.
    pub require_agent_authorship: bool,
}

impl PersistentCommentOptions {
    /// Options for the common case: a bot-owned comment named `name`.
    pub fn new(initial_header: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            initial_header: initial_header.into(),
            update_header: true,
            name: name.into(),
            final_update_message: true,
            as_thread: false,
            identity_marker: None,
            legacy_initial_header: None,
            require_agent_authorship: false,
        }
    }
}

/// One issue-level comment, rendered provider-neutrally.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IssueComment {
    /// Provider identifier.
    pub id: CommentId,
    /// Comment body as the provider stored it.
    pub body: String,
    /// Author login or display name.
    pub author: Option<String>,
    /// RFC 3339 creation timestamp when the provider reports one.
    pub created_at: Option<String>,
    /// Whether the provider could verify the author is the bot; `None` when it cannot.
    pub authored_by_agent: Option<bool>,
    /// Web URL of the comment.
    pub url: Option<String>,
}

impl IssueComment {
    /// A comment with only the fields every provider has.
    pub fn new(id: impl Into<CommentId>, body: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            body: body.into(),
            author: None,
            created_at: None,
            authored_by_agent: None,
            url: None,
        }
    }
}

/// One file read from the repository, used for `.pr_agent.toml` resolution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoFile {
    /// Path relative to the repository root.
    pub path: String,
    /// Raw bytes, because settings files are TOML and must not be lossily decoded.
    pub content: Vec<u8>,
    /// Revision the content was read at, when the provider exposes one.
    pub revision: Option<String>,
}

/// A pull-request provider.
#[async_trait]
pub trait GitProvider: Send + Sync {
    /// Provider identifier, matching the Python `get_git_provider` names (`github`, `gitlab`, …).
    fn provider_name(&self) -> &'static str;

    /// Whether this provider supports a capability.
    ///
    /// Python returns `True` for every capability a provider does not list in its own
    /// `is_supported`, so the default is permissive.
    fn is_supported(&self, _capability: Capability) -> bool {
        true
    }

    /// Prepare per-command state before the command reads anything.
    ///
    /// Python's `get_incremental_commits` mutates the provider; this runs before the provider is
    /// shared, so `&self` methods stay stateless afterwards.
    async fn prepare(&self, _is_incremental: bool) -> Result<()> {
        Ok(())
    }

    /// The incremental-review scope, when the provider resolved one.
    fn incremental(&self) -> Option<&IncrementalPr> {
        None
    }

    /// The changed files of the pull request.
    async fn get_diff_files(&self) -> Result<Vec<FilePatchInfo>>;

    /// The language percentages the provider reports, matching `get_languages`.
    async fn get_languages(&self) -> Result<BTreeMap<String, f64>> {
        Ok(BTreeMap::new())
    }

    /// Head branch name.
    async fn get_pr_branch(&self) -> Result<String>;

    /// Authenticated user identifier.
    async fn get_user_id(&self) -> Result<String>;

    /// The complete pull-request description body.
    async fn get_pr_description_full(&self) -> Result<String>;

    /// Replace the pull-request title and body.
    async fn publish_description(&self, title: &str, body: &str) -> Result<()>;

    /// Publish a top-level comment, returning its identifier when the provider reports one.
    async fn publish_comment(&self, body: &str, options: CommentOptions) -> Result<Option<CommentId>>;

    /// Publish one inline comment.
    async fn publish_inline_comment(&self, comment: InlineComment) -> Result<()>;

    /// Publish several inline comments, in one request where the provider allows it.
    async fn publish_inline_comments(&self, comments: &[InlineComment]) -> Result<()>;

    /// Edit an existing comment, returning whether the provider confirmed the edit.
    async fn edit_comment(&self, id: &CommentId, body: &str) -> Result<bool>;

    /// Delete a comment.
    async fn remove_comment(&self, id: &CommentId) -> Result<()>;

    /// Delete the progress comment a command opened at the start of its run.
    async fn remove_initial_comment(&self) -> Result<()> {
        Ok(())
    }

    /// Reply inside an existing thread.
    async fn reply_to_comment(&self, _id: &CommentId, _body: &str) -> Result<()> {
        Err(PragentError::Unsupported {
            capability: Capability::Other("reply_to_comment".to_owned()),
        })
    }

    /// Publish or update the single comment a command keeps across runs.
    ///
    /// The default mirrors Python's `publish_persistent_comment`: a provider that cannot edit
    /// comments simply publishes a new one.
    async fn publish_persistent_comment(
        &self,
        body: &str,
        options: PersistentCommentOptions,
    ) -> Result<Option<CommentId>> {
        let _ = options;
        self.publish_comment(body, CommentOptions::default()).await
    }

    /// Issue-level comments, newest first, matching `get_issue_comments_newest_first`.
    async fn get_issue_comments(&self) -> Result<Vec<IssueComment>>;

    /// Add a reaction to a comment, returning the reaction identifier when the provider has one.
    async fn add_reaction(&self, _id: &CommentId, _reaction: Reaction) -> Result<Option<ReactionId>> {
        Ok(None)
    }

    /// Remove a reaction previously added.
    async fn remove_reaction(&self, _id: &CommentId, _reaction: &ReactionId) -> Result<bool> {
        Ok(false)
    }

    /// The commit messages of the pull request, newest first as Python joins them.
    async fn get_commit_messages(&self) -> Result<String>;

    /// The repository settings files (`.pr_agent.toml`) the provider can see.
    async fn get_repo_settings_files(&self) -> Result<Vec<RepoFile>>;

    /// One repository file, optionally from the default branch.
    async fn get_repo_file(&self, path: &str, from_default_branch: bool) -> Result<Option<RepoFile>>;

    /// Labels currently on the pull request, optionally refreshed from the provider.
    async fn get_pr_labels(&self, refresh: bool) -> Result<Vec<String>>;

    /// Replace the pull-request labels, returning the provider's confirmation when it has one.
    async fn publish_labels(&self, labels: &[String]) -> Result<Option<bool>>;

    /// Clone the repository into `destination` with credentials configured.
    async fn clone_repository(&self, url: &str, destination: &Path) -> Result<()>;

    /// Web URL of the pull request.
    fn pr_url(&self) -> String;

    /// Provider identifier of the pull request within its repository.
    fn pr_id(&self) -> String;

    /// A link to a line range in the pull request's file view.
    fn line_link(&self, file: &str, start_line: u32, end_line: Option<u32>) -> String;

    /// Whether the provider can verify that the bot authored a comment.
    fn is_comment_authored_by_pr_agent(&self, _comment: &IssueComment) -> bool {
        false
    }

    /// Head commit SHA, when the provider exposes it.
    async fn get_pr_head_sha(&self) -> Result<Option<String>> {
        Ok(None)
    }

    /// CI status of the head commit, when the provider can report it.
    async fn get_head_ci_status(&self) -> Result<Option<String>> {
        if !self.is_supported(Capability::HeadCiStatus) {
            return Err(PragentError::Unsupported {
                capability: Capability::HeadCiStatus,
            });
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Proves the trait is object-safe and that a provider can be written outside this crate.
    struct StubProvider;

    #[async_trait]
    impl GitProvider for StubProvider {
        fn provider_name(&self) -> &'static str {
            "stub"
        }

        fn is_supported(&self, capability: Capability) -> bool {
            !matches!(capability, Capability::GetIssueComments | Capability::HeadCiStatus)
        }

        async fn get_diff_files(&self) -> Result<Vec<FilePatchInfo>> {
            Ok(Vec::new())
        }

        async fn get_pr_branch(&self) -> Result<String> {
            Ok("feature/stub".to_owned())
        }

        async fn get_user_id(&self) -> Result<String> {
            Ok("bot".to_owned())
        }

        async fn get_pr_description_full(&self) -> Result<String> {
            Ok(String::new())
        }

        async fn publish_description(&self, _title: &str, _body: &str) -> Result<()> {
            Ok(())
        }

        async fn publish_comment(&self, _body: &str, _options: CommentOptions) -> Result<Option<CommentId>> {
            Ok(Some(CommentId::new("1")))
        }

        async fn publish_inline_comment(&self, _comment: InlineComment) -> Result<()> {
            Ok(())
        }

        async fn publish_inline_comments(&self, _comments: &[InlineComment]) -> Result<()> {
            Ok(())
        }

        async fn edit_comment(&self, _id: &CommentId, _body: &str) -> Result<bool> {
            Ok(false)
        }

        async fn remove_comment(&self, _id: &CommentId) -> Result<()> {
            Ok(())
        }

        async fn get_issue_comments(&self) -> Result<Vec<IssueComment>> {
            Ok(Vec::new())
        }

        async fn get_commit_messages(&self) -> Result<String> {
            Ok(String::new())
        }

        async fn get_repo_settings_files(&self) -> Result<Vec<RepoFile>> {
            Ok(Vec::new())
        }

        async fn get_repo_file(&self, _path: &str, _from_default_branch: bool) -> Result<Option<RepoFile>> {
            Ok(None)
        }

        async fn get_pr_labels(&self, _refresh: bool) -> Result<Vec<String>> {
            Ok(Vec::new())
        }

        async fn publish_labels(&self, _labels: &[String]) -> Result<Option<bool>> {
            Ok(None)
        }

        async fn clone_repository(&self, _url: &str, _destination: &Path) -> Result<()> {
            Ok(())
        }

        fn pr_url(&self) -> String {
            "https://example.invalid/org/repo/pull/1".to_owned()
        }

        fn pr_id(&self) -> String {
            "1".to_owned()
        }

        fn line_link(&self, file: &str, start_line: u32, end_line: Option<u32>) -> String {
            format!("{file}#L{start_line}-L{}", end_line.unwrap_or(start_line))
        }
    }

    #[tokio::test]
    async fn trait_is_object_safe_and_defaults_match_python() {
        let provider: Box<dyn GitProvider> = Box::new(StubProvider);
        assert_eq!(provider.provider_name(), "stub");
        assert!(!provider.is_supported(Capability::GetIssueComments));
        assert!(provider.is_supported(Capability::GfmMarkdown));
        assert!(provider.is_supported(Capability::PushCode));

        // Python's base `add_reaction` is a no-op returning None.
        assert!(
            provider
                .add_reaction(&CommentId::new("1"), Reaction::Eyes)
                .await
                .unwrap()
                .is_none()
        );
        // Python's base `publish_persistent_comment` falls back to a plain publish.
        let published = provider
            .publish_persistent_comment("body", PersistentCommentOptions::new("#### header", "review"))
            .await
            .unwrap();
        assert_eq!(published, Some(CommentId::new("1")));
        // A capability the provider refuses fails loudly instead of silently doing nothing.
        assert!(matches!(
            provider.get_head_ci_status().await,
            Err(PragentError::Unsupported { .. })
        ));
    }

    #[test]
    fn reactions_round_trip_through_wire_names() {
        for reaction in [
            Reaction::ThumbsUp,
            Reaction::ThumbsDown,
            Reaction::Laugh,
            Reaction::Confused,
            Reaction::Heart,
            Reaction::Hooray,
            Reaction::Rocket,
            Reaction::Eyes,
        ] {
            assert_eq!(reaction.as_str().parse::<Reaction>().unwrap(), reaction);
        }
    }

    #[test]
    fn comment_ids_accept_every_provider_shape() {
        assert_eq!(CommentId::from(42_u64).as_str(), "42");
        assert_eq!(CommentId::from("abc").to_string(), "abc");
    }
}
