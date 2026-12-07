//! The GitHub REST and GraphQL calls the M1 subset makes.
//!
//! Every method names the Python call it replaces, with `file:line`, so a reviewer can check the
//! path and the payload instead of trusting the port. Nothing here formats a credential: the
//! token lives inside [`ApiClient`] and every error string is redacted there.

use std::collections::BTreeMap;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use pragent_core::ports::git::RepoFile;
use pragent_core::{PragentError, ProviderError, ProviderErrorKind, Result};
use reqwest::Method;
use serde_json::{Value, json};

use super::models::{
    ChangedFile, CommitSummary, Compare, Content, IssueComment, Label, PullRequest, Repo, ReviewComment, User,
};
use crate::http::{ApiClient, graphql_error_types};

/// Files per page, matching PyGithub's `per_page=100` (`github_provider.py:2479`).
pub const PER_PAGE: u32 = 100;

/// Percent-encoding set for a path: everything outside the RFC 3986 unreserved characters and
/// the `/` separator, so `.pr_agent.toml` and `src/main.rs` keep their literal shape.
const PATH_ENCODE: &percent_encoding::AsciiSet = &percent_encoding::NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'.')
    .remove(b'_')
    .remove(b'~')
    .remove(b'/');

/// Page ceiling for one paginated listing.
///
/// PyGithub pages until the `Link` header stops; a bound keeps a provider that always returns a
/// `next` link from looping. 100 pages is 10 000 files, well past the 3 000-file response limit
/// GitHub enforces, so a real pull request never reaches it.
pub const MAX_PAGES: u32 = 100;

/// A GitHub API client bound to no particular repository.
pub struct GitHubApi {
    api: ApiClient,
}

impl GitHubApi {
    /// Wrap a configured [`ApiClient`].
    pub fn new(api: ApiClient) -> Self {
        Self { api }
    }

    /// The underlying client, for callers that need the base URL or policy.
    pub fn client(&self) -> &ApiClient {
        &self.api
    }

    async fn get<T: serde::de::DeserializeOwned>(&self, path: &str) -> Result<T> {
        let response = self.api.send(Method::GET, path, None).await?;
        response
            .json()
            .map_err(|error| provider_shape_error("GET", path, error))
    }

    async fn get_opt<T: serde::de::DeserializeOwned>(&self, path: &str) -> Result<Option<T>> {
        match self.api.send(Method::GET, path, None).await {
            Ok(response) => response
                .json_opt()
                .map_err(|error| provider_shape_error("GET", path, error)),
            Err(PragentError::Provider(error)) if error.kind == ProviderErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Follow `Link: rel="next"` from a first page, staying on the configured origin.
    async fn get_all<T: serde::de::DeserializeOwned>(&self, path: &str) -> Result<Vec<T>> {
        let separator = if path.contains('?') { '&' } else { '?' };
        let mut next = format!("{path}{separator}per_page={PER_PAGE}");
        let mut items = Vec::new();
        for _ in 0..MAX_PAGES {
            let response = self.api.send(Method::GET, &next, None).await?;
            let page: Vec<T> = response
                .json()
                .map_err(|error| provider_shape_error("GET", &next, error))?;
            items.extend(page);
            match response.next_page_url() {
                Some(url) if self.same_origin(&url) => next = url,
                Some(url) => {
                    tracing::warn!(url, "refusing a pagination link that leaves the API origin");
                    break;
                }
                None => break,
            }
        }
        Ok(items)
    }

    /// Whether `url` points at the configured API origin.
    ///
    /// A `Link` header is provider-controlled input; Python applies the same check before it
    /// follows a label page (`github_provider.py:2687-2694`).
    fn same_origin(&self, url: &str) -> bool {
        let (Ok(candidate), Ok(base)) = (url::Url::parse(url), url::Url::parse(self.api.base_url())) else {
            return false;
        };
        candidate.scheme() == base.scheme() && candidate.host_str() == base.host_str()
    }

    /// `self.github_client.get_repo(...)` (`github_provider.py:2494-2507`).
    pub async fn get_repo(&self, repo: &str) -> Result<Repo> {
        self.get(&format!("/repos/{repo}")).await
    }

    /// `self._get_pr()` (`github_provider.py:2527-2533`).
    pub async fn get_pull(&self, repo: &str, number: u64) -> Result<PullRequest> {
        self.get(&format!("/repos/{repo}/pulls/{number}")).await
    }

    /// `list(self.pr.get_files())` (`github_provider.py:584`).
    pub async fn list_pull_files(&self, repo: &str, number: u64) -> Result<Vec<ChangedFile>> {
        self.get_all(&format!("/repos/{repo}/pulls/{number}/files")).await
    }

    /// `self._get_merge_base_commit()` (`github_provider.py:847-859`).
    ///
    /// The compare endpoint reports the common ancestor of the two commits; Python uses it so a
    /// base branch that advanced after the pull request opened stays out of the diff.
    pub async fn merge_base(&self, repo: &str, base: &str, head: &str) -> Result<Option<String>> {
        let path = format!("/repos/{repo}/compare/{base}...{head}");
        let compare: Option<Compare> = self
            .get_opt(&path)
            .await
            .map_err(|error| with_context(error, "resolving the merge base"))?;
        Ok(compare
            .map(|compare| compare.merge_base_commit.sha)
            .filter(|sha| !sha.is_empty()))
    }

    /// A repository file read, `repo_obj.get_contents(path, ref=...)` (`github_provider.py:2212`).
    ///
    /// A missing path is `Ok(None)`: Python turns a 404 into an empty string. Any other error
    /// propagates so a transient failure is not cached as "the file does not exist".
    pub async fn get_content(&self, repo: &str, path: &str, git_ref: Option<&str>) -> Result<Option<RepoFile>> {
        let encoded: String = percent_encoding::utf8_percent_encode(path, PATH_ENCODE).to_string();
        let mut url = format!("/repos/{repo}/contents/{encoded}");
        if let Some(git_ref) = git_ref.filter(|value| !value.is_empty()) {
            url.push_str("?ref=");
            url.push_str(&percent_encoding::utf8_percent_encode(git_ref, PATH_ENCODE).to_string());
        }
        let Some(content): Option<Content> = self
            .get_opt(&url)
            .await
            .map_err(|error| with_context(error, "reading a repository file"))?
        else {
            return Ok(None);
        };
        Ok(Some(decode_content(content)?))
    }

    /// `self._get_repo().get_languages()` (`github_provider.py:1948-1951`).
    ///
    /// GitHub answers with bytes per language; Python passes those numbers through unchanged,
    /// so the port does too and lets the caller normalise them.
    pub async fn list_languages(&self, repo: &str) -> Result<BTreeMap<String, f64>> {
        self.get(&format!("/repos/{repo}/languages")).await
    }

    /// `self.pr.get_commits()` (`github_provider.py:2712`).
    pub async fn list_commits(&self, repo: &str, number: u64) -> Result<Vec<CommitSummary>> {
        self.get_all(&format!("/repos/{repo}/pulls/{number}/commits")).await
    }

    /// `self.github_client.get_user()` (`github_provider.py:1967-1981`).
    pub async fn get_user(&self) -> Result<Option<User>> {
        self.get_opt("/user").await
    }

    /// `self.pr.edit(...)` (`github_provider.py:963-974`).
    pub async fn update_pull(&self, repo: &str, number: u64, title: Option<&str>, body: &str) -> Result<()> {
        let mut payload = json!({ "body": body });
        if let Some(title) = title {
            payload["title"] = json!(title);
        }
        self.api
            .send(Method::PATCH, &format!("/repos/{repo}/pulls/{number}"), Some(&payload))
            .await?;
        Ok(())
    }

    /// `self.pr.create_issue_comment(...)` (`github_provider.py:1330-1351`).
    pub async fn create_issue_comment(&self, repo: &str, number: u64, body: &str) -> Result<IssueComment> {
        let payload = json!({ "body": body });
        let response = self
            .api
            .send(
                Method::POST,
                &format!("/repos/{repo}/issues/{number}/comments"),
                Some(&payload),
            )
            .await?;
        response
            .json()
            .map_err(|error| provider_shape_error("POST", &format!("/repos/{repo}/issues/{number}/comments"), error))
    }

    /// `self.pr.get_issue_comments()` (`github_provider.py:1983-1984`).
    pub async fn list_issue_comments(&self, repo: &str, number: u64) -> Result<Vec<IssueComment>> {
        self.get_all(&format!("/repos/{repo}/issues/{number}/comments")).await
    }

    /// `comment.edit(body=...)` (`github_provider.py:1905-1920`).
    pub async fn update_issue_comment(&self, repo: &str, comment_id: u64, body: &str) -> Result<()> {
        let payload = json!({ "body": body });
        self.api
            .send(
                Method::PATCH,
                &format!("/repos/{repo}/issues/comments/{comment_id}"),
                Some(&payload),
            )
            .await?;
        Ok(())
    }

    /// `comment.delete()` (`github_provider.py:1942-1946`).
    pub async fn delete_issue_comment(&self, repo: &str, comment_id: u64) -> Result<()> {
        self.api
            .send(
                Method::DELETE,
                &format!("/repos/{repo}/issues/comments/{comment_id}"),
                None,
            )
            .await?;
        Ok(())
    }

    /// `self.pr.create_review(commit=..., event="COMMENT", comments=[...])`
    /// (`github_provider.py:1440`).
    pub async fn create_review(&self, repo: &str, number: u64, commit: &str, comments: &[Value]) -> Result<()> {
        let payload = json!({ "commit_id": commit, "event": "COMMENT", "comments": comments });
        self.api
            .send(
                Method::POST,
                &format!("/repos/{repo}/pulls/{number}/reviews"),
                Some(&payload),
            )
            .await?;
        Ok(())
    }

    /// `self.pr.create_review_comment(..., subject_type="file")` (`github_provider.py:1353-1366`).
    pub async fn create_review_comment(
        &self,
        repo: &str,
        number: u64,
        commit: &str,
        path: &str,
        body: &str,
    ) -> Result<()> {
        let payload = json!({
            "body": body,
            "commit_id": commit,
            "path": path,
            "subject_type": "file",
        });
        self.api
            .send(
                Method::POST,
                &format!("/repos/{repo}/pulls/{number}/comments"),
                Some(&payload),
            )
            .await?;
        Ok(())
    }

    /// `self.pr.create_review_comment(body, commit, path, position)` (`github_provider.py:1368-1380`).
    pub async fn create_review_comment_at_position(
        &self,
        repo: &str,
        number: u64,
        commit: &str,
        path: &str,
        position: u32,
        body: &str,
    ) -> Result<()> {
        let payload = json!({
            "body": body,
            "commit_id": commit,
            "path": path,
            "position": position,
        });
        self.api
            .send(
                Method::POST,
                &format!("/repos/{repo}/pulls/{number}/comments"),
                Some(&payload),
            )
            .await?;
        Ok(())
    }

    /// `self._comment_reactions_url` / `add_reaction` (`github_provider.py:2359-2377`).
    ///
    /// Review comments have their own reactions endpoint; GitHub answers 404 for a review
    /// comment id on the issue endpoint, which is why Python tracks which ids are review
    /// comments.
    pub async fn add_reaction(
        &self,
        repo: &str,
        comment_id: u64,
        content: &str,
        review_comment: bool,
    ) -> Result<Option<u64>> {
        let kind = if review_comment { "pulls" } else { "issues" };
        let payload = json!({ "content": content });
        let path = format!("/repos/{repo}/{kind}/comments/{comment_id}/reactions");
        let response = self.api.send(Method::POST, &path, Some(&payload)).await?;
        let body: Value = response
            .json()
            .map_err(|error| provider_shape_error("POST", &path, error))?;
        Ok(body.get("id").and_then(Value::as_u64))
    }

    /// `remove_reaction` (`github_provider.py:2378-2387`).
    pub async fn delete_reaction(
        &self,
        repo: &str,
        comment_id: u64,
        reaction_id: &str,
        review_comment: bool,
    ) -> Result<()> {
        let kind = if review_comment { "pulls" } else { "issues" };
        self.api
            .send(
                Method::DELETE,
                &format!("/repos/{repo}/{kind}/comments/{comment_id}/reactions/{reaction_id}"),
                None,
            )
            .await?;
        Ok(())
    }

    /// `self.pr.labels` / the paginated `GET .../labels` refresh (`github_provider.py:2647-2701`).
    pub async fn list_labels(&self, repo: &str, number: u64) -> Result<Vec<String>> {
        let labels: Vec<Label> = self.get_all(&format!("/repos/{repo}/issues/{number}/labels")).await?;
        Ok(labels.into_iter().map(|label| label.name).collect())
    }

    /// `PUT {issue_url}/labels` (`github_provider.py:2637-2645`).
    pub async fn replace_labels(&self, repo: &str, number: u64, labels: &[String]) -> Result<()> {
        let payload = json!(labels);
        self.api
            .send(
                Method::PUT,
                &format!("/repos/{repo}/issues/{number}/labels"),
                Some(&payload),
            )
            .await?;
        Ok(())
    }

    /// `self.pr.get_comments()` (`github_provider.py:2000-2012`).
    pub async fn list_review_comments(&self, repo: &str, number: u64) -> Result<Vec<ReviewComment>> {
        self.get_all(&format!("/repos/{repo}/pulls/{number}/comments")).await
    }

    /// `self._post_graphql(query, variables)` (`github_provider.py:1541-1550`).
    ///
    /// A `RATE_LIMITED` error is the only GraphQL failure Python retries; the rest are surfaced
    /// with the messages GitHub returned, redacted by [`ApiClient`].
    pub async fn graphql(&self, query: &str, variables: Option<Value>) -> Result<Value> {
        let payload = json!({ "query": query, "variables": variables.unwrap_or(Value::Null) });
        let response = self.api.send(Method::POST, "/graphql", Some(&payload)).await?;
        let body: Value = response
            .json()
            .map_err(|error| provider_shape_error("POST", "/graphql", error))?;
        let errors = graphql_error_types(&body);
        if errors.is_empty() {
            return Ok(body);
        }
        let rate_limited = errors.iter().flatten().any(|kind| kind == "RATE_LIMITED");
        let detail: Vec<String> = body
            .get("errors")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .map(|item| {
                        item.get("message")
                            .and_then(Value::as_str)
                            .unwrap_or("GraphQL error")
                            .to_owned()
                    })
                    .collect()
            })
            .unwrap_or_default();
        Err(PragentError::Provider(ProviderError::new(
            "github",
            if rate_limited {
                ProviderErrorKind::RateLimited
            } else {
                ProviderErrorKind::Malformed
            },
            crate::redact::redact_credentials(format!("GraphQL request failed: {}", detail.join("; "))),
        )))
    }
}

/// Decode a `contents` payload into raw bytes, matching PyGithub's `decoded_content`.
fn decode_content(content: Content) -> Result<RepoFile> {
    let bytes = match (content.encoding.as_deref(), content.content.as_deref()) {
        (Some("base64"), Some(encoded)) => {
            let compact: String = encoded.chars().filter(|character| !character.is_whitespace()).collect();
            BASE64.decode(compact).map_err(|error| {
                PragentError::Provider(ProviderError::new(
                    "github",
                    ProviderErrorKind::Malformed,
                    format!("contents payload for {} was not valid base64: {error}", content.path),
                ))
            })?
        }
        _ => Vec::new(),
    };
    Ok(RepoFile {
        path: content.path,
        content: bytes,
        revision: content.sha,
    })
}

fn provider_shape_error(method: &str, path: &str, error: PragentError) -> PragentError {
    let detail = match error {
        PragentError::Json(error) => error.to_string(),
        other => other.to_string(),
    };
    PragentError::Provider(ProviderError::new(
        "github",
        ProviderErrorKind::Malformed,
        crate::redact::redact_credentials(format!("{method} {path} returned an unexpected payload: {detail}")),
    ))
}

fn with_context(error: PragentError, context: &str) -> PragentError {
    match error {
        PragentError::Provider(mut error) => {
            error.message = format!("{context}: {}", error.message);
            PragentError::Provider(error)
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn content_payload_decodes_to_bytes() {
        let content = Content {
            path: "src/lib.rs".into(),
            kind: "file".into(),
            content: Some("aGVsbG8=".into()),
            encoding: Some("base64".into()),
            sha: Some("abc".into()),
        };
        let file = decode_content(content).unwrap();
        assert_eq!(file.content, b"hello");
        assert_eq!(file.revision.as_deref(), Some("abc"));
    }

    #[test]
    fn content_payload_ignores_whitespace_in_base64() {
        let content = Content {
            path: "a.toml".into(),
            kind: "file".into(),
            content: Some("aGVs\nbG8=".into()),
            encoding: Some("base64".into()),
            sha: None,
        };
        assert_eq!(decode_content(content).unwrap().content, b"hello");
    }

    #[test]
    fn an_entry_without_content_decodes_to_empty_bytes() {
        let content = Content {
            path: "submodule".into(),
            kind: "submodule".into(),
            content: None,
            encoding: None,
            sha: None,
        };
        assert!(decode_content(content).unwrap().content.is_empty());
    }
}
