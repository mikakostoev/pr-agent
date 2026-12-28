//! The `plain-diff` provider: review a unified diff with no hosting platform.
//!
//! Ported from `pr_agent/git_providers/plain_diff_provider.py`. Its diff parser
//! (`parse_unified_diff`, `to_hunk_only_patch`, `reconstruct_base_file_checked`) lives in
//! `pragent-diff`, so it arrives through [`UnifiedDiffParser`]; what stays here is the provider
//! contract — the refused capabilities, the identity, and the fact that every output goes to a
//! [`TextSink`] rather than to a pull request.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use pragent_core::ports::SettingsView;
use pragent_core::ports::git::{
    CommentId, CommentOptions, GitProvider, InlineComment, IssueComment, PersistentCommentOptions, Reaction,
    ReactionId, RepoFile,
};
use pragent_core::{Capability, FilePatchInfo, PragentError, Result};

use crate::sink::TextSink;

/// The title a supplied patch gets when the caller does not set `plain_diff.title`.
pub const DEFAULT_PR_TITLE: &str = "Local diff review";

/// The capabilities `PlainDiffGitProvider.is_supported` refuses
/// (`plain_diff_provider.py:203-214`).
pub const REFUSED_CAPABILITIES: [Capability; 7] = [
    Capability::GetIssueComments,
    Capability::GetLabels,
    Capability::EditComment,
    Capability::RemoveComment,
    Capability::HeadCiStatus,
    Capability::HeadStaleness,
    Capability::AuthorHumanCheck,
];

/// Parse a unified diff into provider-neutral file entries.
///
/// Implemented by `pragent-diff`; the port never guesses at a hunk layout, because the entry it
/// produces feeds the byte-compared prompt rendering.
pub trait UnifiedDiffParser: Send + Sync {
    /// Split `diff_text` into file entries with a hunk-only patch, matching
    /// `parse_unified_diff` + `to_hunk_only_patch`.
    fn parse(&self, diff_text: &str) -> Result<Vec<FilePatchInfo>>;
}

/// A parser that refuses: a plain-diff run without a parser cannot invent file entries.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoDiffParser;

impl UnifiedDiffParser for NoDiffParser {
    fn parse(&self, _diff_text: &str) -> Result<Vec<FilePatchInfo>> {
        Err(PragentError::Unsupported {
            capability: Capability::Other("diff_parser".to_owned()),
        })
    }
}

/// A provider that reviews a diff supplied through settings.
pub struct PlainDiffProvider {
    settings: Arc<dyn SettingsView>,
    parser: Arc<dyn UnifiedDiffParser>,
    sink: Arc<dyn TextSink>,
}

impl std::fmt::Debug for PlainDiffProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlainDiffProvider").finish_non_exhaustive()
    }
}

impl PlainDiffProvider {
    /// Read `plain_diff.content` and build a provider.
    ///
    /// `pr_url` is the ignored sentinel Python also ignores
    /// (`plain_diff_provider.py:63-66`).
    pub fn new(settings: Arc<dyn SettingsView>, parser: Arc<dyn UnifiedDiffParser>, sink: Arc<dyn TextSink>) -> Self {
        Self { settings, parser, sink }
    }

    /// The diff text, or the error Python raises when it is missing
    /// (`plain_diff_provider.py:75-78`).
    pub fn diff_text(&self) -> Result<String> {
        let diff_text = self
            .settings
            .get_str("plain_diff.content")
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| {
                PragentError::Config("No diff content provided for the 'plain-diff' git provider".to_owned())
            })?;
        Ok(diff_text)
    }

    fn context(&self, key: &str, default: &str) -> String {
        self.settings
            .get_str(key)
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| default.to_owned())
    }

    /// `get_pr_title` (`plain_diff_provider.py:220-221`).
    pub fn pr_title(&self) -> String {
        self.context("plain_diff.title", DEFAULT_PR_TITLE)
    }
}

#[async_trait]
impl GitProvider for PlainDiffProvider {
    fn provider_name(&self) -> &'static str {
        "plain-diff"
    }

    /// `PlainDiffGitProvider.is_supported` (`plain_diff_provider.py:203-214`).
    fn is_supported(&self, capability: Capability) -> bool {
        !REFUSED_CAPABILITIES.contains(&capability)
    }

    /// `get_diff_files` (`plain_diff_provider.py:99-157`): parse once, then reuse.
    async fn get_diff_files(&self) -> Result<Vec<FilePatchInfo>> {
        self.parser.parse(&self.diff_text()?)
    }

    /// `get_languages` (`plain_diff_provider.py:216-218`).
    ///
    /// Python classifies every changed path through the configured extension map, which is
    /// `pragent-config`'s data; without it there is no language to report.
    async fn get_languages(&self) -> Result<BTreeMap<String, f64>> {
        Ok(BTreeMap::new())
    }

    /// `get_pr_branch` returns the empty string: a supplied diff has no branch.
    async fn get_pr_branch(&self) -> Result<String> {
        Ok(String::new())
    }

    /// `get_user_id` returns `-1` in Python; the port renders it as a string.
    async fn get_user_id(&self) -> Result<String> {
        Ok("-1".to_owned())
    }

    /// `get_pr_description_full` reads `plain_diff.description`
    /// (`plain_diff_provider.py:223-224`).
    async fn get_pr_description_full(&self) -> Result<String> {
        Ok(self.settings.get_str("plain_diff.description").unwrap_or_default())
    }

    /// `publish_description` writes `title\n\nbody` to the output channel
    /// (`plain_diff_provider.py:196-198`).
    async fn publish_description(&self, title: &str, body: &str) -> Result<()> {
        self.sink.write(&format!("{title}\n\n{body}"))
    }

    /// `publish_comment` (`plain_diff_provider.py:191-194`): a temporary comment is dropped so a
    /// "Preparing review…" placeholder never reaches the output.
    async fn publish_comment(&self, body: &str, options: CommentOptions) -> Result<Option<CommentId>> {
        if options.temporary {
            return Ok(None);
        }
        self.sink.write(body)?;
        Ok(None)
    }

    /// Python raises `NotImplementedError`; the port refuses the capability.
    async fn publish_inline_comment(&self, _comment: InlineComment) -> Result<()> {
        Err(PragentError::Unsupported {
            capability: Capability::Other("publish_inline_comment".to_owned()),
        })
    }

    /// Python raises `NotImplementedError`; the port refuses the capability.
    async fn publish_inline_comments(&self, _comments: &[InlineComment]) -> Result<()> {
        Err(PragentError::Unsupported {
            capability: Capability::Other("publish_inline_comment".to_owned()),
        })
    }

    /// `PlainDiffGitProvider` overrides `edit_comment` with a no-op; the capability is refused,
    /// so a caller must not reach here. Failing loudly keeps a silent no-op impossible.
    async fn edit_comment(&self, _id: &CommentId, _body: &str) -> Result<bool> {
        Err(PragentError::Unsupported {
            capability: Capability::EditComment,
        })
    }

    /// `remove_comment` is a no-op in Python; refused here, for the same reason.
    async fn remove_comment(&self, _id: &CommentId) -> Result<()> {
        Err(PragentError::Unsupported {
            capability: Capability::RemoveComment,
        })
    }

    /// `remove_initial_comment` is a no-op in Python.
    async fn remove_initial_comment(&self) -> Result<()> {
        Ok(())
    }

    /// `publish_persistent_comment` falls back to a plain publish.
    async fn publish_persistent_comment(
        &self,
        body: &str,
        _options: PersistentCommentOptions,
    ) -> Result<Option<CommentId>> {
        self.publish_comment(body, CommentOptions::permanent()).await
    }

    /// `get_issue_comments` returns `[]` in Python because `/improve` calls it unguarded. The
    /// capability is refused, so the port fails loudly instead of pretending there is history.
    async fn get_issue_comments(&self) -> Result<Vec<IssueComment>> {
        Err(PragentError::Unsupported {
            capability: Capability::GetIssueComments,
        })
    }

    /// `add_eyes_reaction` returns `None`: a supplied diff has no comment to react to.
    async fn add_reaction(&self, _id: &CommentId, _reaction: Reaction) -> Result<Option<ReactionId>> {
        Ok(None)
    }

    /// `remove_reaction` returns `True`.
    async fn remove_reaction(&self, _id: &CommentId, _reaction: &ReactionId) -> Result<bool> {
        Ok(true)
    }

    /// `get_commit_messages` returns the empty string: a supplied diff has no commits.
    async fn get_commit_messages(&self) -> Result<String> {
        Ok(String::new())
    }

    /// `get_repo_settings` returns `None`: there is no repository to read settings from.
    async fn get_repo_settings_files(&self) -> Result<Vec<RepoFile>> {
        Ok(Vec::new())
    }

    /// No repository, so no file.
    async fn get_repo_file(&self, _path: &str, _from_default_branch: bool) -> Result<Option<RepoFile>> {
        Ok(None)
    }

    /// `get_pr_labels` returns `[]` in Python; labels are refused, so this fails loudly.
    async fn get_pr_labels(&self, _refresh: bool) -> Result<Vec<String>> {
        Err(PragentError::Unsupported {
            capability: Capability::GetLabels,
        })
    }

    /// `publish_labels` is a no-op in Python.
    async fn publish_labels(&self, _labels: &[String]) -> Result<Option<bool>> {
        Ok(None)
    }

    /// A supplied diff has nothing to clone.
    async fn clone_repository(&self, _url: &str, _destination: &Path) -> Result<()> {
        Err(PragentError::Unsupported {
            capability: Capability::Other("clone".to_owned()),
        })
    }

    /// `get_pr_identity` reports an empty URL for a supplied diff.
    fn pr_url(&self) -> String {
        String::new()
    }

    /// A supplied diff has no number.
    fn pr_id(&self) -> String {
        String::new()
    }

    /// No file view exists, so there is no line to link to.
    fn line_link(&self, _file: &str, _start_line: u32, _end_line: Option<u32>) -> String {
        String::new()
    }

    /// A supplied diff has no head commit.
    async fn get_pr_head_sha(&self) -> Result<Option<String>> {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::panic)]

    use super::*;
    use crate::settings::StaticSettings;
    use crate::sink::MemorySink;

    struct StubParser;

    impl UnifiedDiffParser for StubParser {
        fn parse(&self, diff_text: &str) -> Result<Vec<FilePatchInfo>> {
            Ok(vec![FilePatchInfo::new(
                "src/main.rs",
                diff_text.trim().to_owned(),
                pragent_core::EditType::Modified,
            )])
        }
    }

    fn provider(settings: StaticSettings, sink: Arc<MemorySink>) -> PlainDiffProvider {
        PlainDiffProvider::new(Arc::new(settings), Arc::new(StubParser), sink)
    }

    #[tokio::test]
    async fn a_diff_description_is_published_to_the_sink() {
        let sink = Arc::new(MemorySink::new());
        let provider = provider(
            StaticSettings::new().with_str("plain_diff.content", "@@ -1 +1 @@\n-a\n+b"),
            sink.clone(),
        );
        provider.publish_description("title", "body").await.unwrap();
        assert_eq!(sink.written(), vec!["title\n\nbody".to_owned()]);
    }

    #[tokio::test]
    async fn a_temporary_comment_is_not_written() {
        let sink = Arc::new(MemorySink::new());
        let provider = provider(
            StaticSettings::new().with_str("plain_diff.content", "@@ -1 +1 @@"),
            sink.clone(),
        );
        provider
            .publish_comment("Preparing review...", CommentOptions::temporary())
            .await
            .unwrap();
        assert!(sink.written().is_empty());
    }

    #[tokio::test]
    async fn missing_diff_content_is_a_configuration_error() {
        let provider = provider(StaticSettings::new(), Arc::new(MemorySink::new()));
        let error = provider.get_diff_files().await.unwrap_err();
        assert!(matches!(error, PragentError::Config(_)), "{error}");
    }

    #[tokio::test]
    async fn refused_capabilities_fail_loudly() {
        let provider = provider(
            StaticSettings::new().with_str("plain_diff.content", "diff"),
            Arc::new(MemorySink::new()),
        );
        assert!(!provider.is_supported(Capability::GetLabels));
        assert!(provider.is_supported(Capability::GfmMarkdown));
        assert!(matches!(
            provider.get_pr_labels(false).await,
            Err(PragentError::Unsupported { .. })
        ));
        assert!(matches!(
            provider
                .publish_inline_comment(InlineComment {
                    file: "a".into(),
                    line_in_file: "1".into(),
                    body: "b".into(),
                    original_suggestion: None,
                })
                .await,
            Err(PragentError::Unsupported { .. })
        ));
    }

    #[tokio::test]
    async fn identity_matches_pythons_empty_values() {
        let provider = provider(
            StaticSettings::new().with_str("plain_diff.content", "diff"),
            Arc::new(MemorySink::new()),
        );
        assert_eq!(provider.provider_name(), "plain-diff");
        assert_eq!(provider.pr_url(), "");
        assert_eq!(provider.pr_id(), "");
        assert_eq!(provider.get_pr_branch().await.unwrap(), "");
        assert_eq!(provider.get_user_id().await.unwrap(), "-1");
        assert_eq!(provider.pr_title(), DEFAULT_PR_TITLE);
        assert_eq!(provider.get_commit_messages().await.unwrap(), "");
    }

    #[tokio::test]
    async fn the_title_setting_overrides_the_default() {
        let provider = provider(
            StaticSettings::new()
                .with_str("plain_diff.content", "diff")
                .with_str("plain_diff.title", "Custom"),
            Arc::new(MemorySink::new()),
        );
        assert_eq!(provider.pr_title(), "Custom");
    }
}
