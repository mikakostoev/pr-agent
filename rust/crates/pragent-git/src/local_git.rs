//! The `local` provider: review the checkout you are sitting in against another branch.
//!
//! Ported from `pr_agent/git_providers/local_git_provider.py`. There is no hosted pull request,
//! so `/review` and `/describe` write to `review.md` / `description.md` instead of publishing,
//! and every operation that needs a platform is refused rather than silently skipped.
//!
//! The repository is read with `git2` (libgit2) instead of the `git` command line, and every
//! libgit2 call runs inside [`tokio::task::spawn_blocking`]: `git2::Repository` is not `Send`, and
//! a large diff must not block the runtime.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use git2::{BranchType, DiffFindOptions, DiffOptions, FileMode, Oid, Repository};
use pragent_core::ports::SettingsView;
use pragent_core::ports::git::{
    CommentId, CommentOptions, GitProvider, InlineComment, IssueComment, PersistentCommentOptions, Reaction,
    ReactionId, RepoFile,
};
use pragent_core::{Capability, EditType, FilePatchInfo, PragentError, ProviderError, ProviderErrorKind, Result};
use tokio::sync::Mutex;

use crate::sink::{FileSink, TextSink};

/// The capabilities `LocalGitProvider.is_supported` refuses (`local_git_provider.py:74-84`).
pub const REFUSED_CAPABILITIES: [Capability; 6] = [
    Capability::GetIssueComments,
    Capability::GetLabels,
    Capability::GfmMarkdown,
    Capability::HeadCiStatus,
    Capability::HeadStaleness,
    Capability::AuthorHumanCheck,
];

/// A local checkout reviewed as if it were a pull request.
pub struct LocalGitProvider {
    repo_path: PathBuf,
    head_branch: String,
    target_branch: String,
    description_path: PathBuf,
    review_path: PathBuf,
    diff_files: Mutex<Option<Vec<FilePatchInfo>>>,
}

impl std::fmt::Debug for LocalGitProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalGitProvider")
            .field("repo_path", &self.repo_path)
            .field("head_branch", &self.head_branch)
            .field("target_branch", &self.target_branch)
            .finish_non_exhaustive()
    }
}

impl LocalGitProvider {
    /// Open the checkout at `repo_path` and prepare it for a PR-mimic comparison.
    ///
    /// Mirrors `LocalGitProvider.__init__` and `_prepare_repo`
    /// (`local_git_provider.py:45-89`): a dirty worktree and a missing target branch are both
    /// refused, because a diff taken while the tree is dirty would not match what the branch
    /// commits actually contain.
    pub fn open(settings: Arc<dyn SettingsView>, repo_path: impl Into<PathBuf>, target_branch: &str) -> Result<Self> {
        let repo_path = repo_path.into();
        let repo = Repository::open(&repo_path).map_err(|error| config_error(&repo_path, &error))?;
        if repo.state() != git2::RepositoryState::Clean {
            return Err(PragentError::Config(
                "The repository is not in a clean state. Please commit or stash pending changes.".to_owned(),
            ));
        }
        let is_dirty = repo
            .statuses(None)
            .map(|statuses| statuses.iter().any(|entry| entry.status() != git2::Status::IGNORED))
            .unwrap_or(false);
        if is_dirty {
            return Err(PragentError::Config(
                "The repository is not in a clean state. Please commit or stash pending changes.".to_owned(),
            ));
        }
        if repo.find_branch(target_branch, BranchType::Local).is_err() {
            return Err(PragentError::Config(format!("Branch: {target_branch} does not exist")));
        }
        let head = repo.head().map_err(|error| config_error(&repo_path, &error))?;
        let head_branch = if repo.head_detached().unwrap_or(false) {
            let oid = head
                .target()
                .ok_or_else(|| PragentError::Config("the checkout has no HEAD commit".to_owned()))?;
            oid.to_string().chars().take(7).collect()
        } else {
            head.shorthand().unwrap_or_default().to_owned()
        };
        let description_path = configured_path(settings.as_ref(), "local.description_path")
            .unwrap_or_else(|| repo_path.join("description.md"));
        let review_path =
            configured_path(settings.as_ref(), "local.review_path").unwrap_or_else(|| repo_path.join("review.md"));
        Ok(Self {
            repo_path,
            head_branch,
            target_branch: target_branch.to_owned(),
            description_path,
            review_path,
            diff_files: Mutex::new(None),
        })
    }

    /// The checkout root.
    pub fn repo_path(&self) -> &Path {
        &self.repo_path
    }

    /// Write `body` to `path`, using the sanitising file sink.
    fn write(&self, path: &Path, body: &str) -> Result<()> {
        FileSink::new(path).write(body)
    }

    /// `get_repo_file_content` for the target branch (`local_git_provider.py:311-323`).
    ///
    /// Reads the committed target-branch blob, never the working tree, so the change under review
    /// cannot supply its own instruction file.
    async fn target_branch_file(&self, file_path: &str) -> Result<Option<RepoFile>> {
        let repo_path = self.repo_path.clone();
        let target_branch = self.target_branch.clone();
        let file_path = file_path.to_owned();
        tokio::task::spawn_blocking(move || -> Result<Option<RepoFile>> {
            let repo = Repository::open(&repo_path).map_err(|error| config_error(&repo_path, &error))?;
            let target = repo
                .find_branch(&target_branch, BranchType::Local)
                .and_then(|branch| branch.get().peel_to_commit())
                .map_err(|error| config_error(&repo_path, &error))?;
            let tree = target.tree().map_err(|error| config_error(&repo_path, &error))?;
            let Ok(entry) = tree.get_path(Path::new(&file_path)) else {
                return Ok(None);
            };
            let Ok(object) = entry.to_object(&repo) else {
                return Ok(None);
            };
            let Some(blob) = object.as_blob() else {
                return Ok(None);
            };
            Ok(Some(RepoFile {
                path: file_path,
                content: blob.content().to_vec(),
                revision: Some(target.id().to_string()),
            }))
        })
        .await
        .map_err(|error| {
            PragentError::Provider(ProviderError::new(
                "local",
                ProviderErrorKind::Other,
                format!("the repository task did not finish: {error}"),
            ))
        })?
    }
}

fn configured_path(settings: &dyn SettingsView, key: &str) -> Option<PathBuf> {
    settings
        .get_str(key)
        .filter(|value| !value.trim().is_empty())
        .map(PathBuf::from)
}

fn config_error(path: &Path, error: &git2::Error) -> PragentError {
    PragentError::Config(format!("{}: {error}", path.display()))
}

/// Read one side of a diff, mirroring `read_diff_side`: a submodule has no text in this tree.
fn read_side(repo: &Repository, id: Oid, mode: FileMode) -> Option<String> {
    if id.is_zero() || mode == FileMode::Commit {
        return Some(String::new());
    }
    let blob = repo.find_blob(id).ok()?;
    String::from_utf8(blob.content().to_vec()).ok()
}

/// The whole comparison, computed on a blocking thread.
fn compute_diff(repo_path: &Path, target_branch: &str) -> Result<Vec<FilePatchInfo>> {
    let repo = Repository::open(repo_path).map_err(|error| config_error(repo_path, &error))?;
    let head = repo
        .head()
        .and_then(|head| head.peel_to_commit())
        .map_err(|error| config_error(repo_path, &error))?;
    let target = repo
        .find_branch(target_branch, BranchType::Local)
        .and_then(|branch| branch.get().peel_to_commit())
        .map_err(|error| config_error(repo_path, &error))?;
    let merge_base = repo.merge_base(head.id(), target.id()).map_err(|_| {
        PragentError::Config(format!(
            "No merge base found between HEAD and {target_branch:?}. If this is a shallow checkout, fetch more history."
        ))
    })?;
    let base_commit = repo
        .find_commit(merge_base)
        .map_err(|error| config_error(repo_path, &error))?;
    let base_tree = base_commit.tree().map_err(|error| config_error(repo_path, &error))?;
    let head_tree = head.tree().map_err(|error| config_error(repo_path, &error))?;

    let mut options = DiffOptions::new();
    options.include_typechange(true);
    let mut diff = repo
        .diff_tree_to_tree(Some(&base_tree), Some(&head_tree), Some(&mut options))
        .map_err(|error| config_error(repo_path, &error))?;
    let mut find = DiffFindOptions::new();
    find.renames(true);
    diff.find_similar(Some(&mut find))
        .map_err(|error| config_error(repo_path, &error))?;

    let mut files = Vec::with_capacity(diff.deltas().len());
    for index in 0..diff.deltas().len() {
        let Some(delta) = diff.get_delta(index) else {
            continue;
        };
        let new_path = delta.new_file().path();
        let old_path = delta.old_file().path();
        let filename = new_path
            .or(old_path)
            .map(|path| path.to_string_lossy().into_owned())
            .unwrap_or_default();
        let old_filename = match (old_path, new_path) {
            (Some(old), Some(new)) if old != new => Some(old.to_string_lossy().into_owned()),
            _ => None,
        };
        let edit_type = match delta.status() {
            git2::Delta::Added => EditType::Added,
            git2::Delta::Deleted => EditType::Deleted,
            git2::Delta::Renamed => EditType::Renamed,
            git2::Delta::Modified => EditType::Modified,
            _ => EditType::Modified,
        };

        let base_file = read_side(&repo, delta.old_file().id(), delta.old_file().mode());
        let head_file = read_side(&repo, delta.new_file().id(), delta.new_file().mode());
        let patch = git2::Patch::from_diff(&diff, index)
            .ok()
            .flatten()
            .and_then(|mut patch| patch.to_buf().ok())
            .and_then(|buffer| String::from_utf8(buffer.to_vec()).ok());

        match (base_file, head_file, patch) {
            (Some(base_file), Some(head_file), Some(patch)) => {
                let (num_plus_lines, num_minus_lines) = git2::Patch::from_diff(&diff, index)
                    .ok()
                    .flatten()
                    .and_then(|patch| patch.line_stats().ok())
                    .map(|(_, additions, deletions)| (additions as i64, deletions as i64))
                    .unwrap_or((-1, -1));
                files.push(FilePatchInfo {
                    base_file,
                    head_file,
                    patch,
                    filename,
                    tokens: -1,
                    edit_type,
                    old_filename,
                    num_plus_lines,
                    num_minus_lines,
                    language: None,
                    ai_file_summary: None,
                    head_file_is_complete: true,
                    content_fetch_failed: false,
                });
            }
            _ => {
                // Keep the file in the inventory: the shared renderer shows a manual-review
                // notice for it, and dropping it would make the review look complete
                // (`local_git_provider.py:127-140`).
                tracing::warn!(file = %filename, "could not decode a non-UTF-8 file in the local diff");
                files.push(FilePatchInfo {
                    filename,
                    edit_type,
                    old_filename,
                    content_fetch_failed: true,
                    ..FilePatchInfo::default()
                });
            }
        }
    }
    Ok(files)
}

/// Commit messages from `target..HEAD`, joined with a space
/// (`local_git_provider.py:351-357`).
fn commit_messages(repo_path: &Path, target_branch: &str) -> Result<String> {
    let repo = Repository::open(repo_path).map_err(|error| config_error(repo_path, &error))?;
    let head = repo
        .head()
        .and_then(|head| head.peel_to_commit())
        .map_err(|error| config_error(repo_path, &error))?;
    let target = repo
        .find_branch(target_branch, BranchType::Local)
        .and_then(|branch| branch.get().peel_to_commit())
        .map_err(|error| config_error(repo_path, &error))?;
    let mut walk = repo.revwalk().map_err(|error| config_error(repo_path, &error))?;
    walk.push(head.id()).map_err(|error| config_error(repo_path, &error))?;
    walk.hide(target.id())
        .map_err(|error| config_error(repo_path, &error))?;
    let mut messages = Vec::new();
    for oid in walk {
        let oid = oid.map_err(|error| config_error(repo_path, &error))?;
        let commit = repo.find_commit(oid).map_err(|error| config_error(repo_path, &error))?;
        if let Some(message) = commit.message() {
            messages.push(message.to_owned());
        }
    }
    Ok(messages.join(" "))
}

#[async_trait]
impl GitProvider for LocalGitProvider {
    fn provider_name(&self) -> &'static str {
        "local"
    }

    /// `LocalGitProvider.is_supported` (`local_git_provider.py:74-84`).
    fn is_supported(&self, capability: Capability) -> bool {
        !REFUSED_CAPABILITIES.contains(&capability)
    }

    /// `get_diff_files` (`local_git_provider.py:97-165`).
    async fn get_diff_files(&self) -> Result<Vec<FilePatchInfo>> {
        if let Some(files) = self.diff_files.lock().await.clone() {
            return Ok(files);
        }
        let repo_path = self.repo_path.clone();
        let target = self.target_branch.clone();
        let files = tokio::task::spawn_blocking(move || compute_diff(&repo_path, &target))
            .await
            .map_err(|error| {
                PragentError::Provider(ProviderError::new(
                    "local",
                    ProviderErrorKind::Other,
                    format!("the diff task did not finish: {error}"),
                ))
            })??;
        *self.diff_files.lock().await = Some(files.clone());
        Ok(files)
    }

    /// `get_languages` (`local_git_provider.py:298-307`): the configured extension map belongs to
    /// `pragent-config`, so no language is reported here yet.
    async fn get_languages(&self) -> Result<BTreeMap<String, f64>> {
        Ok(BTreeMap::new())
    }

    /// `get_pr_branch` (`local_git_provider.py:309-310`).
    async fn get_pr_branch(&self) -> Result<String> {
        Ok(self.head_branch.clone())
    }

    /// `get_user_id` returns `-1` in Python.
    async fn get_user_id(&self) -> Result<String> {
        Ok("-1".to_owned())
    }

    /// `get_pr_description_full` (`local_git_provider.py:351-357`).
    async fn get_pr_description_full(&self) -> Result<String> {
        let repo_path = self.repo_path.clone();
        let target = self.target_branch.clone();
        tokio::task::spawn_blocking(move || commit_messages(&repo_path, &target))
            .await
            .map_err(|error| {
                PragentError::Provider(ProviderError::new(
                    "local",
                    ProviderErrorKind::Other,
                    format!("the commit-message task did not finish: {error}"),
                ))
            })?
    }

    /// `publish_description` writes `title\nbody` to `description.md`
    /// (`local_git_provider.py:169-171`).
    async fn publish_description(&self, title: &str, body: &str) -> Result<()> {
        self.write(&self.description_path, &format!("{title}\n{body}"))
    }

    /// `publish_comment` writes to `review.md`, dropping temporary progress comments
    /// (`local_git_provider.py:203-210`).
    async fn publish_comment(&self, body: &str, options: CommentOptions) -> Result<Option<CommentId>> {
        if options.temporary {
            return Ok(None);
        }
        self.write(&self.review_path, body)?;
        Ok(None)
    }

    /// Python raises `NotImplementedError`.
    async fn publish_inline_comment(&self, _comment: InlineComment) -> Result<()> {
        Err(PragentError::Unsupported {
            capability: Capability::Other("publish_inline_comment".to_owned()),
        })
    }

    /// Python raises `NotImplementedError`.
    async fn publish_inline_comments(&self, _comments: &[InlineComment]) -> Result<()> {
        Err(PragentError::Unsupported {
            capability: Capability::Other("publish_inline_comment".to_owned()),
        })
    }

    /// No platform means no comment to edit; `edit_comment` is a no-op in Python, refused here.
    async fn edit_comment(&self, _id: &CommentId, _body: &str) -> Result<bool> {
        Err(PragentError::Unsupported {
            capability: Capability::EditComment,
        })
    }

    /// `remove_comment` is a no-op in Python.
    async fn remove_comment(&self, _id: &CommentId) -> Result<()> {
        Ok(())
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

    /// `get_issue_comments` raises `NotImplementedError` in Python
    /// (`local_git_provider.py:362-363`).
    async fn get_issue_comments(&self) -> Result<Vec<IssueComment>> {
        Err(PragentError::Unsupported {
            capability: Capability::GetIssueComments,
        })
    }

    /// `add_eyes_reaction` returns `None`.
    async fn add_reaction(&self, _id: &CommentId, _reaction: Reaction) -> Result<Option<ReactionId>> {
        Ok(None)
    }

    /// `remove_reaction` returns `True`.
    async fn remove_reaction(&self, _id: &CommentId, _reaction: &ReactionId) -> Result<bool> {
        Ok(true)
    }

    /// `get_commit_messages` returns the empty string for the local provider.
    async fn get_commit_messages(&self) -> Result<String> {
        Ok(String::new())
    }

    /// `get_repo_settings` returns `None`: a local run reads `.pr_agent.toml` from the checkout
    /// through the configuration loader, not through the provider.
    async fn get_repo_settings_files(&self) -> Result<Vec<RepoFile>> {
        Ok(Vec::new())
    }

    /// `get_repo_file_content` (`local_git_provider.py:311-323`).
    async fn get_repo_file(&self, path: &str, _from_default_branch: bool) -> Result<Option<RepoFile>> {
        self.target_branch_file(path).await
    }

    /// `get_pr_labels` raises `NotImplementedError`.
    async fn get_pr_labels(&self, _refresh: bool) -> Result<Vec<String>> {
        Err(PragentError::Unsupported {
            capability: Capability::GetLabels,
        })
    }

    /// `publish_labels` is a no-op.
    async fn publish_labels(&self, _labels: &[String]) -> Result<Option<bool>> {
        Ok(None)
    }

    /// A local checkout has no remote to clone.
    async fn clone_repository(&self, _url: &str, _destination: &Path) -> Result<()> {
        Err(PragentError::Unsupported {
            capability: Capability::Other("clone".to_owned()),
        })
    }

    /// `get_pr_identity` reports an empty URL for a local comparison.
    fn pr_url(&self) -> String {
        String::new()
    }

    /// `get_pr_id` returns the empty string for the local provider.
    fn pr_id(&self) -> String {
        String::new()
    }

    /// No file view exists, so there is no line to link to.
    fn line_link(&self, _file: &str, _start_line: u32, _end_line: Option<u32>) -> String {
        String::new()
    }

    /// `get_request_policy_metadata` reports the two branch names.
    async fn get_pr_head_sha(&self) -> Result<Option<String>> {
        let repo_path = self.repo_path.clone();
        let sha = tokio::task::spawn_blocking(move || -> Result<String> {
            let repo = Repository::open(&repo_path).map_err(|error| config_error(&repo_path, &error))?;
            Ok(repo
                .head()
                .and_then(|head| head.peel_to_commit())
                .map(|commit| commit.id().to_string())
                .unwrap_or_default())
        })
        .await
        .map_err(|error| {
            PragentError::Provider(ProviderError::new(
                "local",
                ProviderErrorKind::Other,
                format!("the head lookup did not finish: {error}"),
            ))
        })??;
        Ok(if sha.is_empty() { None } else { Some(sha) })
    }
}

/// The provider's view of its own settings, for callers that need to ask.
pub fn target_branch(provider: &LocalGitProvider) -> &str {
    &provider.target_branch
}

/// Build a provider for the checkout the process is running in.
pub fn open_current(
    settings: Arc<dyn SettingsView>,
    repo_path: &Path,
    target_branch: &str,
) -> Result<LocalGitProvider> {
    LocalGitProvider::open(settings, repo_path, target_branch)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::panic)]

    use super::*;
    use crate::settings::StaticSettings;
    use std::process::Command;

    /// A repository with one commit on `main` and one on `feature`, built with the `git` binary
    /// because libgit2 is write-capable but far more code than a test needs.
    fn fixture_repo() -> tempfile::TempDir {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path();
        let run = |args: &[&str]| {
            let status = Command::new("git")
                .args(args)
                .current_dir(path)
                .env("GIT_AUTHOR_NAME", "Test")
                .env("GIT_AUTHOR_EMAIL", "test@example.com")
                .env("GIT_COMMITTER_NAME", "Test")
                .env("GIT_COMMITTER_EMAIL", "test@example.com")
                .output()
                .unwrap();
            assert!(
                status.status.success(),
                "{args:?}: {}",
                String::from_utf8_lossy(&status.stderr)
            );
        };
        run(&["init", "--initial-branch=main"]);
        run(&["config", "commit.gpgsign", "false"]);
        std::fs::write(path.join("a.txt"), "one\n").unwrap();
        run(&["add", "a.txt"]);
        run(&["commit", "-m", "first commit"]);
        run(&["checkout", "-b", "feature"]);
        std::fs::write(path.join("a.txt"), "one\ntwo\n").unwrap();
        std::fs::write(path.join("b.txt"), "new file\n").unwrap();
        run(&["add", "."]);
        run(&["commit", "-m", "second commit"]);
        directory
    }

    fn provider(directory: &tempfile::TempDir) -> LocalGitProvider {
        LocalGitProvider::open(Arc::new(StaticSettings::new()), directory.path(), "main").unwrap()
    }

    #[tokio::test]
    async fn the_diff_contains_both_changed_files() {
        let directory = fixture_repo();
        let provider = provider(&directory);
        let files = provider.get_diff_files().await.unwrap();
        let names: Vec<&str> = files.iter().map(|file| file.filename.as_str()).collect();
        assert!(names.contains(&"a.txt"), "{names:?}");
        assert!(names.contains(&"b.txt"), "{names:?}");
        let added = files.iter().find(|file| file.filename == "b.txt").unwrap();
        assert_eq!(added.edit_type, EditType::Added);
        assert!(added.patch.contains("+new file"));
        let modified = files.iter().find(|file| file.filename == "a.txt").unwrap();
        assert_eq!(modified.edit_type, EditType::Modified);
        assert_eq!(modified.num_plus_lines, 1);
        assert_eq!(modified.num_minus_lines, 0);
    }

    #[tokio::test]
    async fn the_branch_and_commit_messages_are_reported() {
        let directory = fixture_repo();
        let provider = provider(&directory);
        assert_eq!(provider.get_pr_branch().await.unwrap(), "feature");
        let messages = provider.get_pr_description_full().await.unwrap();
        assert!(messages.contains("second commit"), "{messages}");
        assert!(!messages.contains("first commit"), "{messages}");
    }

    #[tokio::test]
    async fn publishing_writes_the_review_file() {
        let directory = fixture_repo();
        let provider = provider(&directory);
        provider
            .publish_comment("## Review", CommentOptions::permanent())
            .await
            .unwrap();
        let written = std::fs::read_to_string(directory.path().join("review.md")).unwrap();
        assert_eq!(written, "## Review");
        provider
            .publish_comment("Preparing review...", CommentOptions::temporary())
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(directory.path().join("review.md")).unwrap(),
            "## Review"
        );
    }

    #[tokio::test]
    async fn a_repo_file_is_read_from_the_target_branch() {
        let directory = fixture_repo();
        let provider = provider(&directory);
        let file = provider.get_repo_file("a.txt", false).await.unwrap().unwrap();
        // The target branch has the pre-change content, not the working tree's.
        assert_eq!(String::from_utf8_lossy(&file.content), "one\n");
        assert!(provider.get_repo_file("missing.txt", false).await.unwrap().is_none());
    }

    #[test]
    fn a_missing_target_branch_is_refused() {
        let directory = fixture_repo();
        let outcome = LocalGitProvider::open(Arc::new(StaticSettings::new()), directory.path(), "nope");
        assert!(matches!(outcome, Err(PragentError::Config(message)) if message.contains("does not exist")));
    }

    #[test]
    fn a_dirty_worktree_is_refused() {
        let directory = fixture_repo();
        std::fs::write(directory.path().join("a.txt"), "dirty\n").unwrap();
        let outcome = LocalGitProvider::open(Arc::new(StaticSettings::new()), directory.path(), "main");
        assert!(matches!(outcome, Err(PragentError::Config(message)) if message.contains("clean state")));
    }

    #[test]
    fn refused_capabilities_match_python() {
        let directory = fixture_repo();
        let provider = provider(&directory);
        assert!(!provider.is_supported(Capability::GfmMarkdown));
        assert!(!provider.is_supported(Capability::GetLabels));
        assert!(provider.is_supported(Capability::PushCode));
        assert!(provider.is_supported(Capability::EditComment));
    }
}
