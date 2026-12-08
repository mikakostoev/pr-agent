//! The GitHub provider: the M1 commands' pull request, comments and settings files.
//!
//! Ported from `pr_agent/git_providers/github_provider.py` and the parts of
//! `git_providers/git_provider.py` it inherits. The port keeps Python's shape — one provider
//! instance per command run, lazy per-call caching, `&self` trait methods — and its publication
//! contract: a failed write is an error, never a silent success.
//!
//! Three things Python does inline are seams here, because another crate owns them:
//! [`DiffRenderer`] (patch reconstruction, `algo/utils.py::load_large_diff`), [`InlineAnchorer`]
//! (`algo/utils.py::find_line_number_of_relevant_line_in_file`) and [`FileFilter`]
//! (`algo/file_filter.py`). Each defaults to a documented no-op so the provider is usable, and
//! each is replaceable without touching this file.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use pragent_core::ports::SettingsView;
use pragent_core::ports::git::{
    CommentId, CommentOptions, GitProvider, InlineComment, IssueComment, PersistentCommentOptions, Reaction,
    ReactionId, RepoFile,
};
use pragent_core::{
    Capability, FilePatchInfo, IncompleteFilesError, PragentError, ProviderError, ProviderErrorKind, Result,
};
use sha2::{Digest, Sha256};
use tokio::sync::Mutex;

use super::client::GitHubApi;
use super::models::{ChangedFile, IssueComment as IssueCommentPayload, PullRequest};
use super::url::{self, PullRef};
use crate::http::{ApiClient, HttpPolicy, Token};
use crate::identity::{self, INCOMPLETE_GITHUB_FILES_MARKER};
use crate::mentions::neutralize_mentions;
use crate::messages::Messages;
use crate::settings::{self, MAX_COMMENT_CHARS, MAX_PR_TITLE_CHARS};

/// Provider identifier, matching `get_git_provider`'s key.
pub const PROVIDER_NAME: &str = "github";

/// Files Python loads full contents for before it relies on the patch alone
/// (`git_provider.py:74`, `github_provider.py:749-766`).
pub const MAX_FILES_ALLOWED_FULL: usize = 50;

/// Rebuild a unified diff when GitHub omits the patch.
///
/// Python calls `load_large_diff(filename, new_file_content, original_file_content)`
/// (`algo/utils.py`), which lives in `pragent-diff` for the port. The default refuses, so a file
/// whose patch GitHub withheld is marked [`FilePatchInfo::content_fetch_failed`] instead of
/// being dropped from the review.
pub trait DiffRenderer: Send + Sync {
    /// Render the diff of one file.
    fn render(&self, filename: &str, new_content: &str, old_content: &str) -> Result<String>;
}

/// Resolve a `relevant_line_in_file` anchor to a diff position.
///
/// Python calls `find_line_number_of_relevant_line_in_file` (`algo/utils.py`) and falls back to
/// a file-level comment when it answers `-1`. The default answers `None`, which is that fallback.
pub trait InlineAnchorer: Send + Sync {
    /// The 1-based position inside the file's patch, or `None` for a file-level comment.
    fn position(&self, files: &[FilePatchInfo], path: &str, line_in_file: &str) -> Option<u32>;
}

/// Drop the files the repository's `[ignore]` rules exclude.
///
/// Python calls `filter_ignored` (`algo/file_filter.py`) inside `_get_diff_files`. That parser
/// belongs to `pragent-diff`; the default keeps every file, and the ignore rules are applied by
/// whoever owns them.
pub trait FileFilter: Send + Sync {
    /// Whether a changed path survives the ignore rules.
    fn keep(&self, path: &str) -> bool;
}

/// A filter that keeps everything.
#[derive(Debug, Clone, Copy, Default)]
pub struct KeepAllFiles;

impl FileFilter for KeepAllFiles {
    fn keep(&self, _path: &str) -> bool {
        true
    }
}

/// Everything needed to talk to one pull request.
pub struct GitHubConfig {
    /// `owner/repo`.
    pub repo: String,
    /// Pull-request number.
    pub number: u64,
    /// API base, for example `https://api.github.com`.
    pub api_base_url: String,
    /// Web base, for example `https://github.com`.
    pub html_base_url: String,
    /// Web URL of the pull request, as the caller supplied it or GitHub reported it.
    pub html_url: String,
    /// Credential; never printed.
    pub token: Token,
    /// Timeout and retry policy.
    pub policy: HttpPolicy,
    /// Fixed text the provider publishes.
    pub messages: Messages,
}

impl std::fmt::Debug for GitHubConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GitHubConfig")
            .field("repo", &self.repo)
            .field("number", &self.number)
            .field("api_base_url", &self.api_base_url)
            .field("html_base_url", &self.html_base_url)
            .field("html_url", &self.html_url)
            .field("token", &self.token)
            .field("policy", &self.policy)
            .finish_non_exhaustive()
    }
}

/// Per-instance cache; Python keeps the same values as attributes.
#[derive(Default)]
struct State {
    pull: Option<PullRequest>,
    files: Option<Vec<FilePatchInfo>>,
    merge_base: Option<String>,
    labels: Option<Vec<String>>,
    user_login: Option<String>,
    temporary_comments: Vec<CommentId>,
    review_comment_ids: Vec<u64>,
}

/// A GitHub pull-request provider.
pub struct GitHubProvider {
    api: GitHubApi,
    settings: Arc<dyn SettingsView>,
    repo: String,
    number: u64,
    html_base_url: String,
    html_url: String,
    messages: Messages,
    max_comment_chars: usize,
    renderer: Option<Arc<dyn DiffRenderer>>,
    anchorer: Option<Arc<dyn InlineAnchorer>>,
    filter: Arc<dyn FileFilter>,
    state: Mutex<State>,
}

impl std::fmt::Debug for GitHubProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GitHubProvider")
            .field("api", &self.api.client().base_url())
            .field("repo", &self.repo)
            .field("number", &self.number)
            .finish_non_exhaustive()
    }
}

impl GitHubProvider {
    /// Build a provider for an already-parsed reference.
    pub fn new(config: GitHubConfig, settings: Arc<dyn SettingsView>) -> Result<Self> {
        let client = ApiClient::new(PROVIDER_NAME, config.api_base_url, config.token, config.policy)?;
        Ok(Self {
            api: GitHubApi::new(client),
            settings,
            repo: config.repo,
            number: config.number,
            html_base_url: config.html_base_url,
            html_url: config.html_url,
            messages: config.messages,
            max_comment_chars: MAX_COMMENT_CHARS,
            renderer: None,
            anchorer: None,
            filter: Arc::new(KeepAllFiles),
            state: Mutex::new(State::default()),
        })
    }

    /// Build a provider from a pull-request URL and a host credential.
    ///
    /// Mirrors `GithubProvider.__init__` (`github_provider.py:171-207`) for the `user`
    /// deployment: the URL supplies the repository and number, the settings supply the bases and
    /// the token.
    pub fn from_pr_url(pr_url: &str, settings: Arc<dyn SettingsView>, token: Token) -> Result<Self> {
        let parsed: PullRef = url::parse_pr_url(pr_url)?;
        let api_base_url = settings::github_base_url(settings.as_ref());
        let policy = HttpPolicy {
            attempts: settings::ratelimit_retries(settings.as_ref()),
            timeout: settings::http_request_timeout(settings.as_ref()),
            ..HttpPolicy::default()
        };
        Self::new(
            GitHubConfig {
                repo: parsed.repo.clone(),
                number: parsed.number,
                html_base_url: url::html_base_url(&api_base_url),
                api_base_url: api_base_url.clone(),
                html_url: format!(
                    "{}/{}/pull/{}",
                    url::html_base_url(&api_base_url),
                    parsed.repo,
                    parsed.number
                ),
                token,
                policy,
                messages: Messages::english(),
            },
            settings,
        )
    }

    /// Install a patch renderer (see [`DiffRenderer`]).
    #[must_use]
    pub fn with_renderer(mut self, renderer: Arc<dyn DiffRenderer>) -> Self {
        self.renderer = Some(renderer);
        self
    }

    /// Install a patch renderer when one is available.
    #[must_use]
    pub fn with_renderer_opt(mut self, renderer: Option<Arc<dyn DiffRenderer>>) -> Self {
        self.renderer = renderer;
        self
    }

    /// Install the messages the provider publishes.
    #[must_use]
    pub fn with_messages(mut self, messages: Messages) -> Self {
        self.messages = messages;
        self
    }

    /// Install an inline-anchor resolver (see [`InlineAnchorer`]).
    #[must_use]
    pub fn with_anchorer(mut self, anchorer: Arc<dyn InlineAnchorer>) -> Self {
        self.anchorer = Some(anchorer);
        self
    }

    /// Install an inline-anchor resolver when one is available.
    #[must_use]
    pub fn with_anchorer_opt(mut self, anchorer: Option<Arc<dyn InlineAnchorer>>) -> Self {
        self.anchorer = anchorer;
        self
    }

    /// Install a file filter (see [`FileFilter`]).
    #[must_use]
    pub fn with_filter(mut self, filter: Arc<dyn FileFilter>) -> Self {
        self.filter = filter;
        self
    }

    /// `owner/repo`.
    pub fn repo(&self) -> &str {
        &self.repo
    }

    /// Pull-request number.
    pub fn number(&self) -> u64 {
        self.number
    }

    /// Record that `id` is a review comment (on a diff line or a whole file), so its reactions
    /// use the review-comment endpoint (`mark_review_comment`, `github_provider.py:2352-2357`).
    pub async fn mark_review_comment(&self, id: u64) {
        let mut state = self.state.lock().await;
        if !state.review_comment_ids.contains(&id) {
            state.review_comment_ids.push(id);
        }
    }

    /// The pull-request payload, read once per instance.
    async fn pull_request(&self) -> Result<PullRequest> {
        let state = self.state.lock().await;
        if let Some(pull) = &state.pull {
            return Ok(pull.clone());
        }
        drop(state);
        let pull = self.api.get_pull(&self.repo, self.number).await?;
        self.state.lock().await.pull = Some(pull.clone());
        Ok(pull)
    }

    /// Head commit SHA, empty when GitHub did not send one (`get_pr_head_sha`, :979-982).
    async fn head_sha(&self) -> Result<String> {
        Ok(self.pull_request().await?.head.sha)
    }

    /// `get_latest_commit_url` (`github_provider.py:976-977`).
    async fn latest_commit_url(&self) -> Result<String> {
        let commits = self.api.list_commits(&self.repo, self.number).await?;
        if let Some(url) = commits.iter().rev().find_map(|commit| commit.html_url.clone()) {
            return Ok(url);
        }
        Ok(format!(
            "{}/{}/commit/{}",
            self.html_base_url,
            self.repo,
            self.head_sha().await?
        ))
    }

    /// `get_comment_url` (`github_provider.py:993-994`).
    fn comment_url(&self, comment: &IssueComment) -> String {
        comment.url.clone().unwrap_or_default()
    }

    /// `_get_complete_files` (`github_provider.py:575-617`).
    ///
    /// The completeness contract is the point of this method: GitHub caps a changed-file listing
    /// at 3 000 entries, so a short list is treated as a failure with a published notice rather
    /// than as "this pull request changes few files".
    async fn complete_files(&self) -> Result<Vec<ChangedFile>> {
        let pull = self.pull_request().await?;
        let Some(marker) = pull.file_collection_marker() else {
            return Err(incomplete_files(
                "GitHub returned invalid pull-request revision metadata",
            ));
        };
        let files = self.api.list_pull_files(&self.repo, self.number).await?;
        let fresh = self.api.get_pull(&self.repo, self.number).await?;
        if fresh.file_collection_marker().as_ref() != Some(&marker) {
            return Err(incomplete_files(
                "GitHub pull-request revision changed while collecting files",
            ));
        }
        let reported = marker.3;
        if files.len() as i64 != reported {
            return Err(incomplete_files(format!(
                "GitHub returned {} pull-request files but reported {reported}",
                files.len()
            )));
        }
        Ok(files)
    }

    /// `_get_pr_file_content` (`github_provider.py:2535-2558`).
    ///
    /// `Ok(None)` means the read failed; `Ok(Some(""))` is a real empty file, which matters when
    /// a patch has to be reconstructed.
    async fn file_content(&self, sha: &str, path: &str) -> Result<Option<String>> {
        match self.api.get_content(&self.repo, path, Some(sha)).await {
            Ok(Some(file)) => Ok(Some(String::from_utf8_lossy(&file.content).into_owned())),
            Ok(None) => Ok(None),
            Err(PragentError::Provider(error)) if error.kind == ProviderErrorKind::NotFound => Ok(None),
            Err(error) => {
                tracing::warn!(
                    path,
                    sha,
                    error = %error,
                    "reading a pull-request file failed"
                );
                Ok(None)
            }
        }
    }

    /// `_get_merge_base_commit` (`github_provider.py:847-859`).
    async fn merge_base(&self) -> Result<String> {
        let state = self.state.lock().await;
        if let Some(sha) = &state.merge_base {
            return Ok(sha.clone());
        }
        drop(state);
        let pull = self.pull_request().await?;
        let sha = self
            .api
            .merge_base(&self.repo, &pull.base.sha, &pull.head.sha)
            .await?
            .unwrap_or_else(|| pull.base.sha.clone());
        self.state.lock().await.merge_base = Some(sha.clone());
        Ok(sha)
    }

    /// `_publishable_comment` (`github_provider.py:1487-1496`).
    fn publishable_comment(&self, body: &str) -> String {
        let neutralized = neutralize_mentions(body);
        limit_output_characters(&neutralized, self.max_comment_chars)
    }

    /// `_publishable_inline_body` (`github_provider.py:1496-1501`).
    fn publishable_inline_body(&self, body: &str) -> String {
        let neutralized = neutralize_mentions(body);
        limit_output_characters(&neutralized, self.max_comment_chars)
    }

    /// `get_issue_comments_newest_first` (`github_provider.py:1986-1998`).
    async fn issue_comments_newest_first(&self) -> Result<Vec<IssueComment>> {
        let mut comments = self.issue_comments().await?;
        comments.sort_by(|left, right| right.id.as_str().cmp(left.id.as_str()));
        Ok(comments)
    }

    /// `get_issue_comments`, mapped to the provider-neutral shape.
    async fn issue_comments(&self) -> Result<Vec<IssueComment>> {
        let payloads = self.api.list_issue_comments(&self.repo, self.number).await?;
        Ok(payloads.into_iter().map(to_issue_comment).collect())
    }

    /// `_iter_persistent_comments` (`git_provider.py:1223-1244`), one pass over the comments.
    async fn find_persistent_comment(&self, options: &PersistentCommentOptions) -> Result<Option<IssueComment>> {
        let identifiers: Vec<&str> = match &options.identity_marker {
            Some(marker) => vec![marker.as_str(), options.legacy_initial_header.as_deref().unwrap_or("")],
            None => vec![
                options.initial_header.as_str(),
                options.legacy_initial_header.as_deref().unwrap_or(""),
            ],
        };
        let comments = self.issue_comments_newest_first().await?;
        for identifier in identifiers.into_iter().filter(|value| !value.is_empty()) {
            for comment in &comments {
                if !identity::comment_matches_identity(&comment.body, identifier) {
                    continue;
                }
                if identity::comment_carries_other_identity(&comment.body, options.identity_marker.as_deref()) {
                    continue;
                }
                if options.require_agent_authorship && !self.is_comment_authored_by_pr_agent(comment) {
                    continue;
                }
                return Ok(Some(comment.clone()));
            }
        }
        Ok(None)
    }

    /// `publish_persistent_comment_full` (`git_provider.py:1242-1305`).
    async fn publish_persistent_comment_full(
        &self,
        body: &str,
        options: &PersistentCommentOptions,
    ) -> Result<Option<CommentId>> {
        let body = identity::add_comment_identity(body, options.identity_marker.as_deref());
        if let Some(comment) = self.find_persistent_comment(options).await? {
            let latest_commit_url = self.latest_commit_url().await?;
            let comment_url = self.comment_url(&comment);
            let updated = if options.update_header {
                let update_message = self
                    .messages
                    .persistent_update_header(&options.name, &latest_commit_url);
                let anchor = match &options.identity_marker {
                    Some(marker) => identity::render_hidden_marker(marker),
                    None => options.initial_header.clone(),
                };
                let updated_anchor = format!("{anchor}\n\n{update_message}");
                body.replacen(&anchor, &updated_anchor, 1)
            } else {
                body.clone()
            };
            tracing::info!(
                comment = %comment_url,
                name = %options.name,
                "updating the persistent comment to the latest commit"
            );
            if !self.edit_comment(&comment.id, &updated).await? {
                return Err(PragentError::Provider(ProviderError::new(
                    PROVIDER_NAME,
                    ProviderErrorKind::Other,
                    "failed to update the persistent comment",
                )));
            }
            if options.final_update_message {
                let notice = self
                    .messages
                    .persistent_update_notice(&options.name, &comment_url, &latest_commit_url);
                if let Ok(Some(id)) = self.publish_comment(&notice, CommentOptions::permanent()).await {
                    return Ok(Some(id));
                }
                tracing::warn!("the persistent update notice was not published; the comment was updated");
            }
            return Ok(Some(comment.id));
        }
        self.publish_comment(&body, CommentOptions::permanent()).await
    }
}

fn to_issue_comment(payload: IssueCommentPayload) -> IssueComment {
    IssueComment {
        id: CommentId::from(payload.id),
        body: payload.body.unwrap_or_default(),
        author: payload.user.and_then(|user| user.login),
        created_at: payload.created_at,
        authored_by_agent: None,
        url: payload.html_url,
    }
}

/// The `IncompletePullRequestFilesError` of `git_provider.py:126-137`, with its notice and
/// marker, so the caller publishes exactly one notice and still fails the command.
fn incomplete_files(reason: impl std::fmt::Display) -> PragentError {
    const NOTICE_TEMPLATE: &str = "## {bot_name} command was not run\n\n\
GitHub returned an incomplete or inconsistent changed-file set for this pull request, so {bot_name} stopped \
instead of analyzing only part of it.\n\n\
GitHub limits changed-file responses to 3,000 files. If this pull request changes more than 3,000 files, \
split it into smaller pull requests and run the command again. Otherwise, retry the command.";
    tracing::error!(reason = %reason, "GitHub returned an incomplete changed-file set");
    PragentError::IncompleteFiles(IncompleteFilesError::from_template(
        PROVIDER_NAME,
        NOTICE_TEMPLATE,
        INCOMPLETE_GITHUB_FILES_MARKER,
        pragent_core::error::DEFAULT_BOT_NAME,
    ))
}

/// `GitProvider.limit_output_characters` (`git_provider.py:1489-1497`).
fn limit_output_characters(output: &str, max_chars: usize) -> String {
    if output.chars().count() <= max_chars {
        return output.to_owned();
    }
    if max_chars == 0 {
        return String::new();
    }
    let suffix = "...";
    let keep = max_chars.saturating_sub(suffix.chars().count());
    let mut limited: String = output.chars().take(keep).collect();
    limited.push_str(suffix);
    limited
}

/// `GitProvider.limit_title_characters` (`git_provider.py:1499-1508`).
fn limit_title_characters(title: &str, max_chars: usize) -> String {
    if title.chars().count() <= max_chars {
        return title.to_owned();
    }
    tracing::warn!(
        length = title.chars().count(),
        max_chars,
        "truncating an over-long PR title"
    );
    let suffix = "...";
    let keep = max_chars.saturating_sub(suffix.chars().count());
    let mut limited: String = title.chars().take(keep).collect();
    limited.push_str(suffix);
    limited
}

/// Count added/removed lines in a hunk-only patch.
///
/// Mirrors `count_patch_lines` (`algo/git_patch_processing.py`) for the fallback case where
/// GitHub does not send `additions`/`deletions`.
fn count_patch_lines(patch: &str) -> (i64, i64) {
    let mut plus = 0_i64;
    let mut minus = 0_i64;
    for line in patch.lines() {
        if line.starts_with("+++") || line.starts_with("---") {
            continue;
        }
        if line.starts_with('+') {
            plus += 1;
        } else if line.starts_with('-') {
            minus += 1;
        }
    }
    (plus, minus)
}

#[async_trait]
impl GitProvider for GitHubProvider {
    fn provider_name(&self) -> &'static str {
        PROVIDER_NAME
    }

    /// `GithubProvider.is_supported` (`github_provider.py:285-288`).
    ///
    /// GitHub supports every capability except `push_code` under `config.restricted_mode`, and
    /// it supports nothing this port has not implemented yet — those are refused explicitly so a
    /// command skips instead of publishing an empty result.
    fn is_supported(&self, capability: Capability) -> bool {
        match capability {
            Capability::PushCode => !self.settings.get_bool_or("config.restricted_mode", false),
            Capability::Other(name) => !matches!(
                name.as_str(),
                "incremental_review" | "github_app_auth" | "thread_resolution" | "check_runs"
            ),
            _ => true,
        }
    }

    /// Incremental review needs the previous review's markers; it is not part of M1.
    ///
    /// `get_incremental_commits` (`github_provider.py:228-241`) mutates the provider with the
    /// commit range read from a previous comment. Refusing here is loud, so an `-i` run stops
    /// instead of reviewing the full diff and claiming it was incremental.
    async fn prepare(&self, is_incremental: bool) -> Result<()> {
        if is_incremental {
            return Err(PragentError::Unsupported {
                capability: Capability::Other("incremental_review".to_owned()),
            });
        }
        Ok(())
    }

    /// `_get_diff_files` (`github_provider.py:698-845`).
    async fn get_diff_files(&self) -> Result<Vec<FilePatchInfo>> {
        if let Some(files) = self.state.lock().await.files.clone() {
            return Ok(files);
        }
        let pull = self.pull_request().await?;
        let files = self.complete_files().await?;

        let mut diff_files = Vec::with_capacity(files.len());
        let mut loaded = 0_usize;
        for file in files.iter().filter(|file| self.filter.keep(&file.filename)) {
            loaded += 1;
            // Only the first MAX_FILES_ALLOWED_FULL files get full contents; the rest are
            // reviewed from the patch, exactly as Python caps it.
            let avoid_load = loaded >= MAX_FILES_ALLOWED_FULL && file.patch.is_some();
            let reconstruct = file.patch.is_none();

            let head_content = if avoid_load || file.status == "removed" {
                Some(String::new())
            } else {
                self.file_content(&pull.head.sha, &file.filename).await?
            };
            let old_path = file.old_filename();
            let base_content = if avoid_load || file.status == "added" {
                Some(String::new())
            } else {
                let merge_base = self.merge_base().await?;
                let path = old_path.clone().unwrap_or_else(|| file.filename.clone());
                self.file_content(&merge_base, &path).await?
            };

            let (base_file, head_file, patch, content_fetch_failed) = match (head_content, base_content) {
                (Some(head_file), Some(base_file)) => match (&file.patch, &self.renderer) {
                    (Some(patch), _) => (base_file, head_file, patch.clone(), false),
                    (None, Some(renderer)) => {
                        let patch = renderer.render(&file.filename, &head_file, &base_file)?;
                        (base_file, head_file, patch, false)
                    }
                    (None, None) => {
                        tracing::warn!(
                            file = %file.filename,
                            "GitHub omitted the patch and no diff renderer is installed; marking the file as unreadable"
                        );
                        (String::new(), String::new(), String::new(), true)
                    }
                },
                _ => {
                    if reconstruct {
                        tracing::warn!(
                            file = %file.filename,
                            "cannot reconstruct the GitHub patch because a content read failed"
                        );
                        (String::new(), String::new(), String::new(), true)
                    } else {
                        (
                            String::new(),
                            String::new(),
                            file.patch.clone().unwrap_or_default(),
                            true,
                        )
                    }
                }
            };

            let (num_plus_lines, num_minus_lines) = match (file.additions, file.deletions) {
                (Some(plus), Some(minus)) => (plus, minus),
                _ => count_patch_lines(&patch),
            };
            diff_files.push(FilePatchInfo {
                base_file,
                head_file,
                patch,
                filename: file.filename.clone(),
                tokens: -1,
                edit_type: file.edit_type(),
                old_filename: old_path,
                num_plus_lines,
                num_minus_lines,
                language: None,
                ai_file_summary: None,
                head_file_is_complete: true,
                content_fetch_failed,
            });
        }
        self.state.lock().await.files = Some(diff_files.clone());
        Ok(diff_files)
    }

    /// `get_languages` (`github_provider.py:1948-1951`): GitHub reports bytes per language, and
    /// Python passes those numbers through unchanged.
    async fn get_languages(&self) -> Result<BTreeMap<String, f64>> {
        self.api.list_languages(&self.repo).await
    }

    /// `get_pr_branch` (`github_provider.py:1953-1954`).
    async fn get_pr_branch(&self) -> Result<String> {
        Ok(self.pull_request().await?.head.name)
    }

    /// `get_user_id` (`github_provider.py:1967-1981`): an unresolved login is `""`, not an error.
    async fn get_user_id(&self) -> Result<String> {
        if let Some(login) = self.state.lock().await.user_login.clone() {
            return Ok(login);
        }
        match self.api.get_user().await {
            Ok(Some(user)) => {
                let login = user.login.unwrap_or_default();
                self.state.lock().await.user_login = Some(login.clone());
                Ok(login)
            }
            Ok(None) => Ok(String::new()),
            Err(error) => {
                tracing::warn!(error = %error, "could not resolve the GitHub user id");
                Ok(String::new())
            }
        }
    }

    /// `get_pr_description_full` (`github_provider.py:1964-1965`).
    async fn get_pr_description_full(&self) -> Result<String> {
        Ok(self.pull_request().await?.body.unwrap_or_default())
    }

    /// `publish_description` (`github_provider.py:963-974`).
    ///
    /// `title` is never omitted: the trait takes `&str`, while Python's `None` means "leave the
    /// title alone". A caller that wants that behaviour passes the current title back.
    async fn publish_description(&self, title: &str, body: &str) -> Result<()> {
        let neutral_body = neutralize_mentions(body);
        let body = limit_output_characters(&neutral_body, self.max_comment_chars);
        let title = limit_title_characters(&neutralize_mentions(title), MAX_PR_TITLE_CHARS);
        self.api.update_pull(&self.repo, self.number, Some(&title), &body).await
    }

    /// `publish_comment` (`github_provider.py:1330-1351`).
    async fn publish_comment(&self, body: &str, options: CommentOptions) -> Result<Option<CommentId>> {
        if options.temporary && !settings::publish_output_progress(self.settings.as_ref()) {
            tracing::debug!("skipping a temporary comment because publish_output_progress is off");
            return Ok(None);
        }
        let body = self.publishable_comment(body);
        let published = self.api.create_issue_comment(&self.repo, self.number, &body).await?;
        let id = CommentId::from(published.id);
        if let Some(login) = published.user.and_then(|user| user.login) {
            self.state.lock().await.user_login = Some(login);
        }
        if options.temporary {
            self.state.lock().await.temporary_comments.push(id.clone());
        }
        Ok(Some(id))
    }

    /// `publish_inline_comment` (`github_provider.py:1353-1366`).
    async fn publish_inline_comment(&self, comment: InlineComment) -> Result<()> {
        let body = self.publishable_inline_body(&comment.body);
        let path = comment.file.trim().trim_matches('`').trim().to_owned();
        let files = self.state.lock().await.files.clone();
        let position = match (&self.anchorer, files) {
            (Some(anchorer), Some(files)) => anchorer.position(&files, &path, &comment.line_in_file),
            _ => None,
        };
        let commit = self.head_sha().await?;
        match position {
            // No line anchor: GitHub accepts the finding as a file-level review comment.
            None => {
                self.api
                    .create_review_comment(&self.repo, self.number, &commit, &path, &body)
                    .await
            }
            Some(position) => {
                self.api
                    .create_review_comment_at_position(&self.repo, self.number, &commit, &path, position, &body)
                    .await
            }
        }
    }

    /// `publish_inline_comments` (`github_provider.py:1382-1486`).
    ///
    /// The batch goes out as one review; when GitHub rejects the batch, each comment is retried
    /// on its own so one unanchorable suggestion does not lose the rest.
    async fn publish_inline_comments(&self, comments: &[InlineComment]) -> Result<()> {
        if comments.is_empty() {
            return Ok(());
        }
        let commit = self.head_sha().await?;
        let mut payloads = Vec::with_capacity(comments.len());
        for comment in comments {
            let body = self.publishable_inline_body(&comment.body);
            let path = comment.file.trim().trim_matches('`').trim().to_owned();
            payloads.push(serde_json::json!({
                "path": path,
                "position": anchor_position(self, &path, &comment.line_in_file).await,
                "body": body,
            }));
        }
        match self
            .api
            .create_review(&self.repo, self.number, &commit, &payloads)
            .await
        {
            Ok(()) => Ok(()),
            Err(PragentError::Provider(error)) if error.status == Some(422) => {
                tracing::info!("GitHub rejected the inline review batch; publishing each comment separately");
                for payload in &payloads {
                    let path = payload["path"].as_str().unwrap_or_default();
                    let body = payload["body"].as_str().unwrap_or_default();
                    match payload["position"].as_u64() {
                        Some(position) => {
                            self.api
                                .create_review_comment_at_position(
                                    &self.repo,
                                    self.number,
                                    &commit,
                                    path,
                                    position as u32,
                                    body,
                                )
                                .await?;
                        }
                        None => {
                            self.api
                                .create_review_comment(&self.repo, self.number, &commit, path, body)
                                .await?;
                        }
                    }
                }
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    /// `edit_comment` (`github_provider.py:1905-1920`): a refused edit is `false`, not an error.
    async fn edit_comment(&self, id: &CommentId, body: &str) -> Result<bool> {
        let body = self.publishable_comment(body);
        let Ok(id) = id.as_str().parse::<u64>() else {
            return Ok(false);
        };
        match self.api.update_issue_comment(&self.repo, id, &body).await {
            Ok(()) => Ok(true),
            Err(error) => {
                tracing::warn!(error = %error, comment = id, "failed to edit a GitHub comment");
                Ok(false)
            }
        }
    }

    /// `remove_comment` (`github_provider.py:1942-1946`): a failure is logged, not propagated.
    async fn remove_comment(&self, id: &CommentId) -> Result<()> {
        let Ok(id) = id.as_str().parse::<u64>() else {
            return Ok(());
        };
        if let Err(error) = self.api.delete_issue_comment(&self.repo, id).await {
            tracing::warn!(error = %error, comment = id, "failed to remove a GitHub comment");
        }
        Ok(())
    }

    /// `remove_initial_comment` (`github_provider.py:1934-1940`).
    async fn remove_initial_comment(&self) -> Result<()> {
        let temporary = {
            let state = self.state.lock().await;
            state.temporary_comments.clone()
        };
        for id in temporary {
            self.remove_comment(&id).await?;
        }
        self.state.lock().await.temporary_comments.clear();
        Ok(())
    }

    /// `publish_persistent_comment` (`github_provider.py:996-1019`).
    async fn publish_persistent_comment(
        &self,
        body: &str,
        options: PersistentCommentOptions,
    ) -> Result<Option<CommentId>> {
        if options.as_thread {
            // Thread publishing puts the comment inside the review thread instead of the issue
            // thread; that needs the review-thread GraphQL mutation, which is not part of M1.
            tracing::warn!(
                name = %options.name,
                "publishing the persistent comment as an issue comment: review-thread mode is not implemented"
            );
        }
        if self.settings.get_bool_or("github.publish_as_check_run", false) {
            // Checks need the Checks API and an app credential; refusing is honest, and the
            // command falls back to a comment.
            tracing::warn!(
                "github.publish_as_check_run is set but Check Runs are not part of M1; publishing a comment"
            );
        }
        self.publish_persistent_comment_full(body, &options).await
    }

    /// `get_issue_comments_newest_first` (`github_provider.py:1986-1998`).
    async fn get_issue_comments(&self) -> Result<Vec<IssueComment>> {
        self.issue_comments_newest_first().await
    }

    /// `add_reaction` (`github_provider.py:2363-2377`).
    async fn add_reaction(&self, id: &CommentId, reaction: Reaction) -> Result<Option<ReactionId>> {
        let Ok(comment_id) = id.as_str().parse::<u64>() else {
            return Ok(None);
        };
        let review_comment = self.state.lock().await.review_comment_ids.contains(&comment_id);
        match self
            .api
            .add_reaction(&self.repo, comment_id, reaction.as_str(), review_comment)
            .await
        {
            Ok(id) => Ok(id.map(|id| ReactionId::new(id.to_string()))),
            Err(error) => {
                tracing::warn!(error = %error, comment = comment_id, "failed to add a reaction");
                Ok(None)
            }
        }
    }

    /// `remove_reaction` (`github_provider.py:2378-2387`).
    async fn remove_reaction(&self, id: &CommentId, reaction_id: &ReactionId) -> Result<bool> {
        let Ok(comment_id) = id.as_str().parse::<u64>() else {
            return Ok(false);
        };
        let review_comment = self.state.lock().await.review_comment_ids.contains(&comment_id);
        match self
            .api
            .delete_reaction(&self.repo, comment_id, reaction_id.as_str(), review_comment)
            .await
        {
            Ok(()) => Ok(true),
            Err(error) => {
                tracing::warn!(error = %error, comment = comment_id, "failed to remove a reaction");
                Ok(false)
            }
        }
    }

    /// `get_commit_messages` (`github_provider.py:2712-2730`).
    ///
    /// The `CONFIG.MAX_COMMITS_TOKENS` clip Python applies here is a token-budget concern, which
    /// `pragent-prompt` owns; the command applies it to this string.
    async fn get_commit_messages(&self) -> Result<String> {
        let commits = self.api.list_commits(&self.repo, self.number).await?;
        let messages: Vec<String> = commits
            .into_iter()
            .enumerate()
            .map(|(index, commit)| format!("{}. {}", index + 1, commit.commit.message))
            .collect();
        Ok(messages.join("\n"))
    }

    /// `get_repo_settings` (`github_provider.py:2034-2089`) for the repository-local file.
    ///
    /// Python also merges a global settings repository and per-directory files; both are
    /// configuration layering and stay in `pragent-config`.
    async fn get_repo_settings_files(&self) -> Result<Vec<RepoFile>> {
        let pull = self.pull_request().await?;
        let git_ref = if pull.base.sha.is_empty() {
            None
        } else {
            Some(pull.base.sha.as_str())
        };
        match self.api.get_content(&self.repo, ".pr_agent.toml", git_ref).await? {
            Some(file) => Ok(vec![file]),
            None => Ok(Vec::new()),
        }
    }

    /// `get_repo_file_content` (`github_provider.py:2212-2235`): a missing file is `None` and
    /// any other failure propagates, so a transient error is not cached as "no settings".
    async fn get_repo_file(&self, path: &str, from_default_branch: bool) -> Result<Option<RepoFile>> {
        let git_ref = if from_default_branch {
            None
        } else {
            let pull = self.pull_request().await?;
            if pull.base.sha.is_empty() {
                None
            } else {
                Some(pull.base.sha)
            }
        };
        self.api.get_content(&self.repo, path, git_ref.as_deref()).await
    }

    /// `get_pr_labels` (`github_provider.py:2647-2701`).
    ///
    /// A failed read is an error, never an empty list: `publish_labels` replaces the whole set,
    /// so an empty read would wipe every label a human added.
    async fn get_pr_labels(&self, refresh: bool) -> Result<Vec<String>> {
        if !refresh {
            if let Some(labels) = self.state.lock().await.labels.clone() {
                return Ok(labels);
            }
        }
        let labels = self.api.list_labels(&self.repo, self.number).await?;
        self.state.lock().await.labels = Some(labels.clone());
        Ok(labels)
    }

    /// `publish_labels` (`github_provider.py:2637-2645`).
    async fn publish_labels(&self, labels: &[String]) -> Result<Option<bool>> {
        match self.api.replace_labels(&self.repo, self.number, labels).await {
            Ok(()) => {
                self.state.lock().await.labels = Some(labels.to_vec());
                Ok(Some(true))
            }
            Err(error) => {
                tracing::warn!(error = %error, "failed to publish labels");
                Ok(Some(false))
            }
        }
    }

    /// `clone` (`git_provider.py:660-740`).
    ///
    /// libgit2 is linked without a TLS backend in the default build, so only local and `file://`
    /// remotes work. The `remote-clone` feature adds https; without it this refuses instead of
    /// failing halfway through a download.
    async fn clone_repository(&self, clone_url: &str, destination: &Path) -> Result<()> {
        let url = redaction_safe_clone_url(clone_url);
        if (url.starts_with("https://") || url.starts_with("http://")) && !cfg!(feature = "remote-clone") {
            return Err(PragentError::Unsupported {
                capability: Capability::Other("remote_clone".to_owned()),
            });
        }
        let destination = destination.to_path_buf();
        let url_for_clone = url.clone();
        tokio::task::spawn_blocking(move || -> Result<()> {
            git2::Repository::clone(&url_for_clone, &destination).map_err(|error| {
                PragentError::Provider(ProviderError::new(
                    PROVIDER_NAME,
                    ProviderErrorKind::Other,
                    crate::redact::redact_credentials(format!("clone of {} failed: {error}", url_for_clone)),
                ))
            })?;
            Ok(())
        })
        .await
        .map_err(|error| {
            PragentError::Provider(ProviderError::new(
                PROVIDER_NAME,
                ProviderErrorKind::Other,
                format!("the clone task did not finish: {error}"),
            ))
        })?
    }

    /// The pull-request web URL, from GitHub when the caller's URL was an API URL.
    fn pr_url(&self) -> String {
        self.html_url.clone()
    }

    /// `get_pr_id` (`github_provider.py:2746-2751`).
    fn pr_id(&self) -> String {
        format!("{}/{}", self.repo, self.number)
    }

    /// `get_line_link` (`github_provider.py:2732-2744`).
    ///
    /// `start_line == 0` is the port's replacement for Python's `-1` sentinel, which `u32`
    /// cannot carry; it means "no line anchor" and links to the file.
    fn line_link(&self, file: &str, start_line: u32, end_line: Option<u32>) -> String {
        let hash = Sha256::digest(file.as_bytes());
        let hash = hex::encode(hash);
        let start = start_line;
        let end = end_line.filter(|end| *end >= start);
        if start == 0 {
            return format!(
                "{}/{}/pull/{}/files#diff-{hash}",
                self.html_base_url, self.repo, self.number
            );
        }
        match end {
            Some(end) if end != start => format!(
                "{}/{}/pull/{}/files#diff-{hash}R{start}-R{end}",
                self.html_base_url, self.repo, self.number
            ),
            _ => format!(
                "{}/{}/pull/{}/files#diff-{hash}R{start}",
                self.html_base_url, self.repo, self.number
            ),
        }
    }

    /// `is_comment_authored_by_pr_agent` (`github_provider.py:1122-1141`).
    ///
    /// Resolved for a user deployment only; an app deployment authenticates with an installation
    /// token and resolves its own login through the app JWT, which is not part of M1.
    fn is_comment_authored_by_pr_agent(&self, comment: &IssueComment) -> bool {
        if self.settings.get_str("github.deployment_type").as_deref() == Some("app") {
            return false;
        }
        let Some(author) = comment.author.as_deref() else {
            return false;
        };
        match self.state.try_lock() {
            Ok(state) => state
                .user_login
                .as_deref()
                .is_some_and(|login| login.eq_ignore_ascii_case(author)),
            Err(_) => false,
        }
    }

    /// `get_pr_head_sha` (`github_provider.py:979-982`).
    async fn get_pr_head_sha(&self) -> Result<Option<String>> {
        let sha = self.head_sha().await?;
        Ok(if sha.is_empty() { None } else { Some(sha) })
    }
}

/// Resolve one anchor, if the provider has an anchorer and the files are loaded.
async fn anchor_position(provider: &GitHubProvider, path: &str, line_in_file: &str) -> Option<u32> {
    let anchorer = provider.anchorer.as_ref()?;
    let files = provider.state.lock().await.files.clone()?;
    anchorer.position(&files, path, line_in_file)
}

/// Remove credentials from a clone URL before it reaches libgit2 or a log line.
fn redaction_safe_clone_url(clone_url: &str) -> String {
    crate::redact::redact_credentials(clone_url)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn provider() -> GitHubProvider {
        let settings: Arc<dyn SettingsView> = Arc::new(crate::settings::StaticSettings::new());
        GitHubProvider::new(
            GitHubConfig {
                repo: "org/repo".to_owned(),
                number: 5,
                api_base_url: "https://api.github.com".to_owned(),
                html_base_url: "https://github.com".to_owned(),
                html_url: "https://github.com/org/repo/pull/5".to_owned(),
                token: Token::new("ghp_token"),
                policy: HttpPolicy::no_retry(std::time::Duration::from_secs(1)),
                messages: Messages::english(),
            },
            settings,
        )
        .unwrap()
    }

    #[test]
    fn output_is_limited_with_the_python_suffix() {
        assert_eq!(limit_output_characters("abcdef", 4), "a...");
        assert_eq!(limit_output_characters("abc", 10), "abc");
        assert_eq!(limit_output_characters("abcdef", 0), "");
    }

    #[test]
    fn titles_are_limited_to_the_github_maximum() {
        let title = "x".repeat(300);
        let limited = limit_title_characters(&title, MAX_PR_TITLE_CHARS);
        assert_eq!(limited.chars().count(), MAX_PR_TITLE_CHARS);
        assert!(limited.ends_with("..."));
    }

    #[test]
    fn line_links_match_pythons_shape() {
        let provider = provider();
        let range = provider.line_link("src/main.rs", 10, Some(12));
        assert!(range.contains("/pull/5/files#diff-"));
        assert!(range.ends_with("R10-R12"));
        let single = provider.line_link("src/main.rs", 10, None);
        assert!(single.ends_with("R10"));
        let file_only = provider.line_link("src/main.rs", 0, None);
        assert!(!file_only.contains("R0"));
    }

    #[test]
    fn pr_id_names_repository_and_number() {
        let provider = provider();
        assert_eq!(provider.pr_id(), "org/repo/5");
        assert_eq!(provider.pr_url(), "https://github.com/org/repo/pull/5");
    }

    #[test]
    fn unsupported_capabilities_are_refused() {
        let provider = provider();
        assert!(provider.is_supported(Capability::GfmMarkdown));
        assert!(provider.is_supported(Capability::PushCode));
        assert!(!provider.is_supported(Capability::Other("incremental_review".to_owned())));
        assert!(!provider.is_supported(Capability::Other("check_runs".to_owned())));
    }

    #[test]
    fn restricted_mode_refuses_push_code() {
        let settings: Arc<dyn SettingsView> =
            Arc::new(crate::settings::StaticSettings::new().with_bool("config.restricted_mode", true));
        let provider = GitHubProvider::new(
            GitHubConfig {
                repo: "org/repo".to_owned(),
                number: 1,
                api_base_url: "https://api.github.com".to_owned(),
                html_base_url: "https://github.com".to_owned(),
                html_url: String::new(),
                token: Token::new("x"),
                policy: HttpPolicy::no_retry(std::time::Duration::from_secs(1)),
                messages: Messages::english(),
            },
            settings,
        )
        .unwrap();
        assert!(!provider.is_supported(Capability::PushCode));
    }

    #[test]
    fn incremental_prepare_is_refused() {
        let provider = provider();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let outcome = runtime.block_on(provider.prepare(true));
        assert!(matches!(outcome, Err(PragentError::Unsupported { .. })));
        assert!(runtime.block_on(provider.prepare(false)).is_ok());
    }

    #[test]
    fn patch_line_counts_skip_file_headers() {
        let patch = "--- a/file\n+++ b/file\n context\n+added\n-removed\n";
        assert_eq!(count_patch_lines(patch), (1, 1));
    }

    #[test]
    fn incomplete_files_carries_the_notice_and_marker() {
        let error = incomplete_files("count mismatch");
        let PragentError::IncompleteFiles(error) = error else {
            panic!("expected the incomplete-files error");
        };
        assert!(error.notice.contains("not run"));
        assert!(error.notice.contains("3,000 files"));
        assert_eq!(error.notice_marker, INCOMPLETE_GITHUB_FILES_MARKER);
    }

    #[test]
    fn clone_urls_lose_their_userinfo() {
        assert_eq!(
            redaction_safe_clone_url("https://bot:ghp_secret@github.com/org/repo.git"),
            "https://github.com/org/repo.git"
        );
    }
}
