//! Wire shapes of the GitHub REST and GraphQL payloads this crate reads.
//!
//! Only the fields the M1 subset consumes are modelled; everything else is ignored by serde, so
//! a payload that grows a field keeps working. Field names follow the REST documentation the
//! Python client (`PyGithub`) reads.

use pragent_core::EditType;
use serde::{Deserialize, Serialize};

/// `GET /repos/{owner}/{repo}/pulls/{pull_number}` (`github_provider.py:2527` `_get_pr`).
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct PullRequest {
    /// Pull-request number inside its repository.
    #[serde(default)]
    pub number: u64,
    /// Title.
    #[serde(default)]
    pub title: String,
    /// Description body.
    #[serde(default)]
    pub body: Option<String>,
    /// Web URL.
    #[serde(default)]
    pub html_url: Option<String>,
    /// API URL of the issue this pull request is also visible as.
    #[serde(default)]
    pub issue_url: Option<String>,
    /// Open/closed state.
    #[serde(default)]
    pub state: Option<String>,
    /// Head side.
    #[serde(default)]
    pub head: GitRef,
    /// Base side.
    #[serde(default)]
    pub base: GitRef,
    /// Number of changed files GitHub counted for the whole pull request.
    #[serde(default)]
    pub changed_files: Option<i64>,
    /// Number of commits GitHub counted.
    #[serde(default)]
    pub commits: Option<i64>,
    /// Labels currently on the pull request.
    #[serde(default)]
    pub labels: Vec<Label>,
    /// Author.
    #[serde(default)]
    pub user: Option<User>,
}

impl PullRequest {
    /// The marker Python compares before and after listing files, to notice a pull request that
    /// moved underneath the listing (`_file_collection_marker`, `github_provider.py:564-573`).
    pub fn file_collection_marker(&self) -> Option<(String, String, String, i64)> {
        let head_sha = self.head.sha.clone();
        let base_sha = self.base.sha.clone();
        let base_ref = self.base.name.clone();
        let changed = self.changed_files?;
        if head_sha.is_empty() || base_sha.is_empty() || base_ref.is_empty() || changed < 0 {
            return None;
        }
        Some((head_sha, base_sha, base_ref, changed))
    }
}

/// One side of a pull request.
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct GitRef {
    /// Branch name.
    #[serde(rename = "ref", default)]
    pub name: String,
    /// Commit the side points at.
    #[serde(default)]
    pub sha: String,
    /// Repository the side belongs to.
    #[serde(default)]
    pub repo: Option<Repo>,
}

/// `GET /repos/{owner}/{repo}` (`github_provider.py:2501` `_get_repo`).
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct Repo {
    /// `owner/repo`.
    #[serde(default)]
    pub full_name: String,
    /// Branch a pull request targets by default.
    #[serde(default)]
    pub default_branch: Option<String>,
    /// Web URL.
    #[serde(default)]
    pub html_url: Option<String>,
}

/// A label in a list payload.
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct Label {
    /// Label text.
    #[serde(default)]
    pub name: String,
}

/// A user in a list payload.
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct User {
    /// Login name.
    #[serde(default)]
    pub login: Option<String>,
}

/// One entry of `GET /repos/{owner}/{repo}/pulls/{pull_number}/files`
/// (`github_provider.py:584`).
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct ChangedFile {
    /// Path after the change.
    #[serde(default)]
    pub filename: String,
    /// Path before the change, for a rename.
    #[serde(default)]
    pub previous_filename: Option<String>,
    /// `added`, `removed`, `modified`, `renamed`, or something this port does not model.
    #[serde(default)]
    pub status: String,
    /// Added line count.
    #[serde(default)]
    pub additions: Option<i64>,
    /// Removed line count.
    #[serde(default)]
    pub deletions: Option<i64>,
    /// Unified hunk text; omitted by GitHub for a large diff.
    #[serde(default)]
    pub patch: Option<String>,
    /// Blob the file points at.
    #[serde(default)]
    pub sha: Option<String>,
}

impl ChangedFile {
    /// The edit type GitHub's `status` maps to (`github_provider.py:793-805`).
    pub fn edit_type(&self) -> EditType {
        match self.status.as_str() {
            "added" => EditType::Added,
            "removed" => EditType::Deleted,
            "renamed" => EditType::Renamed,
            "modified" => EditType::Modified,
            _ => EditType::Unknown,
        }
    }

    /// The path before the change, only for a rename (`github_provider.py:747`).
    pub fn old_filename(&self) -> Option<String> {
        if self.status == "renamed" {
            self.previous_filename.clone()
        } else {
            None
        }
    }
}

/// `GET /repos/{owner}/{repo}/contents/{path}` (`github_provider.py:2212`).
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct Content {
    /// Path as GitHub echoes it.
    #[serde(default)]
    pub path: String,
    /// `file`, `dir`, `symlink`, or `submodule`.
    #[serde(rename = "type", default)]
    pub kind: String,
    /// Base64 body, absent for entries that carry no text.
    #[serde(default)]
    pub content: Option<String>,
    /// `base64` when `content` is present.
    #[serde(default)]
    pub encoding: Option<String>,
    /// Blob SHA.
    #[serde(default)]
    pub sha: Option<String>,
}

/// `GET /repos/{owner}/{repo}/compare/{base}...{head}` (`github_provider.py:847`).
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct Compare {
    /// The common ancestor the diff is computed against.
    #[serde(default)]
    pub merge_base_commit: CommitSummary,
}

/// One entry of `GET /repos/{owner}/{repo}/pulls/{pull_number}/commits`
/// (`github_provider.py:2712`).
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct CommitSummary {
    /// Commit SHA.
    #[serde(default)]
    pub sha: String,
    /// Web URL.
    #[serde(default)]
    pub html_url: Option<String>,
    /// Commit payload.
    #[serde(default)]
    pub commit: CommitDetail,
    /// Parent SHAs, when GitHub includes them.
    #[serde(default)]
    pub parents: Option<Vec<CommitParent>>,
}

/// The nested `commit` object of a commit payload.
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct CommitDetail {
    /// Full commit message, untrimmed.
    #[serde(default)]
    pub message: String,
}

/// One entry of a commit's `parents` array.
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct CommitParent {
    /// Parent SHA.
    #[serde(default)]
    pub sha: String,
}

/// One issue-level comment (`GET /repos/{owner}/{repo}/issues/{issue_number}/comments`,
/// `github_provider.py:1983`).
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct IssueComment {
    /// Comment id.
    #[serde(default)]
    pub id: u64,
    /// Body as stored.
    #[serde(default)]
    pub body: Option<String>,
    /// Author.
    #[serde(default)]
    pub user: Option<User>,
    /// RFC 3339 creation timestamp.
    #[serde(default)]
    pub created_at: Option<String>,
    /// Web URL.
    #[serde(default)]
    pub html_url: Option<String>,
    /// Set on a reply inside a review thread.
    #[serde(default)]
    pub in_reply_to_id: Option<u64>,
}

/// One inline review comment (`GET /repos/{owner}/{repo}/pulls/{pull_number}/comments`,
/// `github_provider.py:2000`).
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct ReviewComment {
    /// Comment id.
    #[serde(default)]
    pub id: u64,
    /// Body as stored.
    #[serde(default)]
    pub body: Option<String>,
    /// Author.
    #[serde(default)]
    pub user: Option<User>,
    /// Web URL.
    #[serde(default)]
    pub html_url: Option<String>,
    /// File the comment anchors to.
    #[serde(default)]
    pub path: Option<String>,
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn pull_request_payload_parses_with_optional_fields_absent() {
        let payload = serde_json::json!({
            "number": 7,
            "head": {"ref": "feature", "sha": "aaaa"},
            "base": {"ref": "main", "sha": "bbbb"}
        });
        let pr: PullRequest = serde_json::from_value(payload).unwrap();
        assert_eq!(pr.number, 7);
        assert_eq!(pr.head.name, "feature");
        assert!(pr.body.is_none());
        assert!(pr.file_collection_marker().is_none());
    }

    #[test]
    fn file_collection_marker_rejects_incomplete_metadata() {
        let mut pr = PullRequest {
            head: GitRef {
                sha: "aaaa".into(),
                ..GitRef::default()
            },
            base: GitRef {
                name: "main".into(),
                sha: "bbbb".into(),
                ..GitRef::default()
            },
            changed_files: Some(3),
            ..PullRequest::default()
        };
        assert_eq!(
            pr.file_collection_marker(),
            Some(("aaaa".to_owned(), "bbbb".to_owned(), "main".to_owned(), 3))
        );
        pr.changed_files = None;
        assert!(pr.file_collection_marker().is_none());
    }

    #[test]
    fn status_maps_to_edit_type() {
        for (status, expected) in [
            ("added", EditType::Added),
            ("removed", EditType::Deleted),
            ("renamed", EditType::Renamed),
            ("modified", EditType::Modified),
            ("copied", EditType::Unknown),
        ] {
            let file = ChangedFile {
                status: status.to_owned(),
                ..ChangedFile::default()
            };
            assert_eq!(file.edit_type(), expected);
        }
    }
}
