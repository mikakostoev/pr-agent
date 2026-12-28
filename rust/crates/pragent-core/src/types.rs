//! Diff, commit and comment types that travel between providers, commands and the CLI.

use serde::{Deserialize, Serialize};

/// How a file changed, mirroring `algo/types.py::EDIT_TYPE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EditType {
    /// The file did not exist before.
    Added,
    /// The file does not exist after.
    Deleted,
    /// The file exists on both sides with different content.
    Modified,
    /// The file moved.
    Renamed,
    /// The provider did not say, or said something the port does not model.
    #[default]
    Unknown,
}

/// One changed file as a provider reports it, mirroring `algo/types.py::FilePatchInfo`.
///
/// `tokens` and the line counters use `-1` for "not computed yet", matching Python's sentinel
/// rather than inventing an `Option` that every call site would have to unwrap.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FilePatchInfo {
    /// File content on the base side.
    pub base_file: String,
    /// File content on the head side.
    pub head_file: String,
    /// Unified diff for this file.
    pub patch: String,
    /// Path after the change.
    pub filename: String,
    /// Token count, or `-1` when not computed.
    pub tokens: i64,
    /// How the file changed.
    pub edit_type: EditType,
    /// Path before the change, for renames.
    pub old_filename: Option<String>,
    /// Added line count, or `-1` when not computed.
    pub num_plus_lines: i64,
    /// Removed line count, or `-1` when not computed.
    pub num_minus_lines: i64,
    /// Detected language, when the caller resolved one.
    pub language: Option<String>,
    /// Model-written one-line summary, when a command produced one.
    pub ai_file_summary: Option<String>,
    /// Whether the head side is the whole file rather than a fragment.
    pub head_file_is_complete: bool,
    /// Whether the provider could not read one side, making the patch untrustworthy.
    pub content_fetch_failed: bool,
}

impl FilePatchInfo {
    /// Build a file entry from the parts every provider has.
    pub fn new(filename: impl Into<String>, patch: impl Into<String>, edit_type: EditType) -> Self {
        Self {
            filename: filename.into(),
            patch: patch.into(),
            edit_type,
            tokens: -1,
            num_plus_lines: -1,
            num_minus_lines: -1,
            head_file_is_complete: true,
            ..Self::default()
        }
    }

    /// Python's `FilePatchInfo.__post_init__` sentinel check, kept as an explicit helper.
    pub fn token_count_known(&self) -> bool {
        self.tokens >= 0
    }
}

/// One commit of a pull request, mirroring `git_provider.py::PRCommit`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrCommit {
    /// Commit SHA.
    pub sha: String,
    /// Commit message as the provider reports it.
    pub message: String,
    /// Web URL of the commit.
    pub url: String,
    /// Parent SHAs when the provider exposes them.
    pub parents: Option<Vec<String>>,
}

impl PrCommit {
    /// Build a commit without parents.
    pub fn new(sha: impl Into<String>, message: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            sha: sha.into(),
            message: message.into(),
            url: url.into(),
            parents: None,
        }
    }
}

/// Incremental-review bookkeeping, mirroring `git_provider.py::IncrementalPR`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct IncrementalPr {
    /// Whether only the commits since the last review are in scope.
    pub is_incremental: bool,
    /// Provider-specific commit range, when the provider exposes one.
    pub commits_range: Option<String>,
    /// First commit that has not been reviewed yet.
    pub first_new_commit: Option<PrCommit>,
    /// Commit the previous review covered.
    pub last_seen_commit: Option<PrCommit>,
    /// Head SHA the scope was resolved against.
    pub head_sha: Option<String>,
}

impl IncrementalPr {
    /// The SHA of the first unreviewed commit, as Python's `first_new_commit_sha`.
    pub fn first_new_commit_sha(&self) -> Option<&str> {
        self.first_new_commit.as_ref().map(|commit| commit.sha.as_str())
    }

    /// The SHA of the previously reviewed commit, as Python's `last_seen_commit_sha`.
    pub fn last_seen_commit_sha(&self) -> Option<&str> {
        self.last_seen_commit.as_ref().map(|commit| commit.sha.as_str())
    }
}

/// File state captured at one revision, mirroring `git_provider.py::FileContentSnapshot`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileContentSnapshot {
    /// File contents at the revision.
    pub contents: String,
    /// Whether the file existed at the revision.
    pub exists: bool,
    /// Opaque provider-owned revision marker; consumers must not interpret it.
    pub revision: Option<String>,
}

/// One reply inside a prior code-suggestion thread.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreadReply {
    /// Author display name as the provider reports it.
    pub author: String,
    /// Message body, already stripped by the provider.
    pub message: String,
}

/// A prior code-suggestion thread a provider reports for discussion context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeSuggestionThread {
    /// Provider-owned thread identifier, rendered as a string for neutrality.
    pub thread_id: String,
    /// Provider-owned thread status, rendered as a string for neutrality.
    pub status: String,
    /// File the thread is anchored to.
    pub file: Option<String>,
    /// First line of the anchor.
    pub start_line: Option<u32>,
    /// Last line of the anchor.
    pub end_line: Option<u32>,
    /// Raw opener body.
    pub suggestion: String,
    /// Replies oldest first, with provider noise already removed.
    pub replies: Vec<ThreadReply>,
    /// `None` when the provider cannot verify who opened the thread.
    pub authored_by_agent: Option<bool>,
}

impl CodeSuggestionThread {
    /// Replies that carry a non-blank message, mirroring `text_replies()`.
    pub fn text_replies(&self) -> Vec<&ThreadReply> {
        self.replies
            .iter()
            .filter(|reply| !reply.message.trim().is_empty())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_file_entry_uses_python_sentinels() {
        let file = FilePatchInfo::new("src/main.rs", "@@ -1 +1 @@", EditType::Modified);
        assert_eq!(file.tokens, -1);
        assert_eq!(file.num_plus_lines, -1);
        assert_eq!(file.num_minus_lines, -1);
        assert!(!file.token_count_known());
        assert!(file.head_file_is_complete);
        assert!(!file.content_fetch_failed);
    }

    #[test]
    fn edit_type_serde_matches_python_names() {
        let json = serde_json::to_string(&EditType::Renamed).unwrap();
        assert_eq!(json, "\"renamed\"");
        let parsed: EditType = serde_json::from_str("\"added\"").unwrap();
        assert_eq!(parsed, EditType::Added);
    }

    #[test]
    fn incremental_pr_exposes_commit_shas() {
        let incremental = IncrementalPr {
            is_incremental: true,
            first_new_commit: Some(PrCommit::new("abc", "msg", "url")),
            last_seen_commit: Some(PrCommit::new("def", "msg", "url")),
            ..IncrementalPr::default()
        };
        assert_eq!(incremental.first_new_commit_sha(), Some("abc"));
        assert_eq!(incremental.last_seen_commit_sha(), Some("def"));
    }

    #[test]
    fn text_replies_drops_blank_messages() {
        let thread = CodeSuggestionThread {
            thread_id: "1".into(),
            status: "open".into(),
            file: Some("a.py".into()),
            start_line: Some(1),
            end_line: None,
            suggestion: "suggestion".into(),
            replies: vec![
                ThreadReply {
                    author: "bot".into(),
                    message: "  ".into(),
                },
                ThreadReply {
                    author: "dev".into(),
                    message: "why?".into(),
                },
            ],
            authored_by_agent: None,
        };
        assert_eq!(thread.text_replies().len(), 1);
    }
}
