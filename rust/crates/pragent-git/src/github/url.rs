//! GitHub URL shapes: pull-request and issue URLs, and the web base that goes with an API base.
//!
//! Ported from `pr_agent/git_providers/github_provider.py:310-372` and `:2389-2446`. A URL is
//! provider input, so every parser here returns a typed error instead of guessing.

use pragent_core::{PragentError, Result};

/// `_is_ghe_com_api_host`: GitHub Enterprise Cloud with data residency serves the REST API on
/// `api.<subdomain>.ghe.com`.
fn is_ghe_com_api_host(netloc: &str) -> bool {
    netloc.starts_with("api.") && netloc.ends_with(".ghe.com")
}

/// `_is_api_url`.
fn is_api_url(parsed: &url::Url) -> bool {
    let netloc = parsed.host_str().unwrap_or_default();
    netloc == "api.github.com" || is_ghe_com_api_host(netloc) || parsed.path().starts_with("/api/v3/")
}

/// `_html_base_url`: the web origin that pairs with an API base.
pub fn html_base_url(base_url: &str) -> String {
    if let Some(index) = base_url.find("api/") {
        return base_url[..index].trim_end_matches('/').to_owned();
    }
    let Ok(parsed) = url::Url::parse(base_url) else {
        return "https://github.com".to_owned();
    };
    let netloc = parsed.host_str().unwrap_or_default();
    if is_ghe_com_api_host(netloc) {
        return format!("https://{}", &netloc["api.".len()..]);
    }
    "https://github.com".to_owned()
}

/// A parsed GitHub pull-request reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PullRef {
    /// `owner/repo`.
    pub repo: String,
    /// Pull-request number.
    pub number: u64,
}

/// A parsed GitHub issue reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IssueRef {
    /// `owner/repo`.
    pub repo: String,
    /// Issue number.
    pub number: u64,
}

/// Normalise the path the way Python does, dropping a GHE `/api/v3` prefix.
fn path_parts(parsed: &url::Url) -> Vec<String> {
    let path = if let Some(rest) = parsed.path().strip_prefix("/api/v3/") {
        format!("/{rest}")
    } else {
        parsed.path().to_owned()
    };
    path.trim_matches('/')
        .split('/')
        .filter(|part| !part.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

/// `_parse_pr_url` (`github_provider.py:2389-2416`).
pub fn parse_pr_url(pr_url: &str) -> Result<PullRef> {
    let parsed = url::Url::parse(pr_url).map_err(|error| invalid_url(pr_url, &error.to_string()))?;
    let api = is_api_url(&parsed);
    let parts = path_parts(&parsed);
    if api {
        if parts.len() < 5 || parts[3] != "pulls" {
            return Err(invalid_url(pr_url, "not a GitHub pull-request URL"));
        }
        let number =
            parse_number(&parts[4]).ok_or_else(|| invalid_url(pr_url, "pull-request number is not an integer"))?;
        return Ok(PullRef {
            repo: format!("{}/{}", parts[1], parts[2]),
            number,
        });
    }
    if parts.len() < 4 || parts[2] != "pull" {
        return Err(invalid_url(pr_url, "not a GitHub pull-request URL"));
    }
    let number = parse_number(&parts[3]).ok_or_else(|| invalid_url(pr_url, "pull-request number is not an integer"))?;
    Ok(PullRef {
        repo: format!("{}/{}", parts[0], parts[1]),
        number,
    })
}

/// `_parse_issue_url` (`github_provider.py:2418-2445`).
pub fn parse_issue_url(issue_url: &str) -> Result<IssueRef> {
    let parsed = url::Url::parse(issue_url).map_err(|error| invalid_url(issue_url, &error.to_string()))?;
    let api = is_api_url(&parsed);
    let parts = path_parts(&parsed);
    if api {
        if parts.len() < 5 || parts[3] != "issues" {
            return Err(invalid_url(issue_url, "not a GitHub issue URL"));
        }
        let number = parse_number(&parts[4]).ok_or_else(|| invalid_url(issue_url, "issue number is not an integer"))?;
        return Ok(IssueRef {
            repo: format!("{}/{}", parts[1], parts[2]),
            number,
        });
    }
    if parts.len() < 4 || parts[2] != "issues" {
        return Err(invalid_url(issue_url, "not a GitHub issue URL"));
    }
    let number = parse_number(&parts[3]).ok_or_else(|| invalid_url(issue_url, "issue number is not an integer"))?;
    Ok(IssueRef {
        repo: format!("{}/{}", parts[0], parts[1]),
        number,
    })
}

/// `_get_url_resource` (`github_provider.py:330-339`): the resource segment of a URL.
pub fn url_resource(url: &str) -> String {
    let Ok(parsed) = url::Url::parse(url) else {
        return String::new();
    };
    let api = is_api_url(&parsed);
    let index = if api { 3 } else { 2 };
    path_parts(&parsed).get(index).cloned().unwrap_or_default()
}

fn parse_number(value: &str) -> Option<u64> {
    value.parse::<u64>().ok()
}

fn invalid_url(url: &str, reason: &str) -> PragentError {
    PragentError::Config(format!("{}: {reason}", crate::redact::redact_credentials(url)))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn web_pull_url_parses() {
        assert_eq!(
            parse_pr_url("https://github.com/org/repo/pull/12").unwrap(),
            PullRef {
                repo: "org/repo".to_owned(),
                number: 12
            }
        );
    }

    #[test]
    fn api_pull_url_parses() {
        assert_eq!(
            parse_pr_url("https://api.github.com/repos/org/repo/pulls/7").unwrap(),
            PullRef {
                repo: "org/repo".to_owned(),
                number: 7
            }
        );
    }

    #[test]
    fn ghe_api_pull_url_parses() {
        assert_eq!(
            parse_pr_url("https://ghe.example.com/api/v3/repos/org/repo/pulls/3").unwrap(),
            PullRef {
                repo: "org/repo".to_owned(),
                number: 3
            }
        );
    }

    #[test]
    fn non_pull_urls_are_rejected() {
        assert!(parse_pr_url("https://github.com/org/repo/issues/12").is_err());
        assert!(parse_pr_url("https://github.com/org/repo/pull/notanumber").is_err());
        assert!(parse_pr_url("not a url").is_err());
    }

    #[test]
    fn issue_url_parses() {
        assert_eq!(
            parse_issue_url("https://github.com/org/repo/issues/4").unwrap(),
            IssueRef {
                repo: "org/repo".to_owned(),
                number: 4
            }
        );
    }

    #[test]
    fn html_base_matches_python() {
        assert_eq!(html_base_url("https://api.github.com"), "https://github.com");
        assert_eq!(
            html_base_url("https://ghe.example.com/api/v3"),
            "https://ghe.example.com"
        );
        assert_eq!(html_base_url("https://api.acme.ghe.com"), "https://acme.ghe.com");
    }

    #[test]
    fn url_resource_reads_the_segment_after_the_repo() {
        assert_eq!(url_resource("https://github.com/org/repo/pull/1"), "pull");
        assert_eq!(url_resource("https://api.github.com/repos/org/repo/pulls/1"), "pulls");
        assert_eq!(url_resource("https://github.com/org/repo"), "");
    }
}
