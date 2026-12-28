//! The HTTP layer every provider in this crate shares.
//!
//! One `reqwest::Client`, one credential, one retry policy read from settings, and one place
//! where a status code becomes a [`ProviderErrorKind`]. Nothing here formats a credential into
//! a message: [`ApiClient`] holds a [`Token`] whose `Debug`/`Display` are already redacted, and
//! every error string goes through [`crate::redact::redact_credentials`].

use std::fmt;
use std::time::Duration;

use pragent_core::{PragentError, ProviderError, ProviderErrorKind, Result};
use reqwest::header::{HeaderMap, HeaderValue, LINK, RETRY_AFTER};
use reqwest::{Method, StatusCode};
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::redact::redact_credentials;

/// A provider credential that cannot be printed.
#[derive(Clone, PartialEq, Eq)]
pub struct Token(String);

impl Token {
    /// Wrap a credential.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// The credential, for the authorization header only.
    ///
    /// Named `expose` so a reviewer can grep for the two places that legitimately read it.
    pub fn expose(&self) -> &str {
        &self.0
    }

    /// Whether a credential was configured at all.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl fmt::Debug for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Token(<redacted>)")
    }
}

impl fmt::Display for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted>")
    }
}

/// Retry and timeout policy for provider calls.
///
/// `attempts` is the total number of tries, matching Python's `GITHUB.RATELIMIT_RETRIES`
/// meaning ("total attempts for retryable GitHub diff collection failures").
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpPolicy {
    /// Total attempts, at least 1.
    pub attempts: u32,
    /// Timeout for one attempt.
    pub timeout: Duration,
    /// First backoff delay; doubles per attempt.
    pub base_backoff: Duration,
    /// Ceiling for one backoff delay.
    pub max_backoff: Duration,
    /// Ceiling for a provider-supplied `Retry-After`.
    pub max_retry_after: Duration,
}

impl Default for HttpPolicy {
    fn default() -> Self {
        Self {
            attempts: 1,
            timeout: Duration::from_secs_f64(crate::settings::DEFAULT_HTTP_REQUEST_TIMEOUT_SECS),
            base_backoff: Duration::from_secs(2),
            max_backoff: Duration::from_secs(30),
            max_retry_after: Duration::from_secs(30),
        }
    }
}

impl HttpPolicy {
    /// A policy that never retries and never waits, for deterministic tests.
    pub fn no_retry(timeout: Duration) -> Self {
        Self {
            attempts: 1,
            timeout,
            base_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
            max_retry_after: Duration::ZERO,
        }
    }

    /// The delay before attempt `attempt` (1-based), doubling from `base_backoff`.
    fn backoff(&self, attempt: u32) -> Duration {
        let factor = 1_u32 << attempt.saturating_sub(1).min(16);
        self.base_backoff.saturating_mul(factor).min(self.max_backoff)
    }
}

/// One HTTP response, kept whole so callers can read headers as well as the body.
#[derive(Debug, Clone)]
pub struct ApiResponse {
    /// Status the provider answered with.
    pub status: StatusCode,
    /// Response headers, for pagination and rate-limit diagnostics.
    pub headers: HeaderMap,
    body: Vec<u8>,
}

impl ApiResponse {
    /// The body as text, lossily decoded the way Python decodes a GitHub payload.
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    /// Decode the body as JSON.
    pub fn json<T: DeserializeOwned>(&self) -> Result<T> {
        serde_json::from_slice(&self.body).map_err(|error| {
            PragentError::Provider(ProviderError::new(
                "http",
                ProviderErrorKind::Malformed,
                format!("response was not valid JSON: {error}"),
            ))
        })
    }

    /// Decode the body as JSON, or `None` for an empty body.
    pub fn json_opt<T: DeserializeOwned>(&self) -> Result<Option<T>> {
        if self.body.iter().all(u8::is_ascii_whitespace) {
            return Ok(None);
        }
        self.json().map(Some)
    }

    /// The `rel="next"` target of the `Link` header, matching `_next_page_url`
    /// (`pr_agent/git_providers/github_provider.py:107-115`).
    pub fn next_page_url(&self) -> Option<String> {
        let link = self.headers.get(LINK)?.to_str().ok()?;
        for part in link.split(',') {
            let part = part.trim();
            let Some(close) = part.find('>') else { continue };
            if !part[close..].contains("rel=\"next\"") {
                continue;
            }
            let Some(open) = part.find('<') else { continue };
            return Some(part[open + 1..close].to_owned());
        }
        None
    }

    /// `Retry-After` in seconds, when the provider sent a usable one.
    pub fn retry_after(&self) -> Option<Duration> {
        self.headers
            .get(RETRY_AFTER)?
            .to_str()
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()
            .map(Duration::from_secs)
    }

    /// `X-RateLimit-Remaining: 0`, which GitHub puts on a rate-limited 403.
    pub fn rate_limit_exhausted(&self) -> bool {
        self.headers
            .get("x-ratelimit-remaining")
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.trim() == "0")
    }
}

/// A client for one provider base URL and one credential.
pub struct ApiClient {
    http: reqwest::Client,
    base_url: String,
    token: Token,
    policy: HttpPolicy,
    provider: &'static str,
}

impl fmt::Debug for ApiClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApiClient")
            .field("base_url", &self.base_url)
            .field("token", &self.token)
            .field("policy", &self.policy)
            .field("provider", &self.provider)
            .finish_non_exhaustive()
    }
}

impl ApiClient {
    /// Build a client. `base_url` has no trailing slash; paths are appended as-is.
    pub fn new(provider: &'static str, base_url: impl Into<String>, token: Token, policy: HttpPolicy) -> Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(policy.timeout)
            .user_agent(concat!("pr-agent-rs/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|error| {
                PragentError::Provider(ProviderError::new(
                    provider,
                    ProviderErrorKind::Other,
                    format!("could not build the HTTP client: {error}"),
                ))
            })?;
        Ok(Self {
            http,
            base_url: base_url.into(),
            token,
            policy,
            provider,
        })
    }

    /// The base URL this client talks to.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// The retry policy in force.
    pub fn policy(&self) -> &HttpPolicy {
        &self.policy
    }

    /// Absolute URL for a provider path such as `/repos/org/repo`.
    pub fn url(&self, path_or_url: &str) -> String {
        if path_or_url.starts_with("http://") || path_or_url.starts_with("https://") {
            path_or_url.to_owned()
        } else {
            format!("{}/{}", self.base_url, path_or_url.trim_start_matches('/'))
        }
    }

    /// Send a request, retrying the failures Python retries.
    pub async fn send(&self, method: Method, path_or_url: &str, body: Option<&Value>) -> Result<ApiResponse> {
        let url = self.url(path_or_url);
        let attempts = self.policy.attempts.max(1);
        let mut attempt = 1_u32;
        loop {
            let outcome = self.send_once(method.clone(), &url, body).await;
            let retryable = match &outcome {
                Ok(response) => retryable_kind(kind_for_status(response)),
                Err(PragentError::Provider(error)) => retryable_kind(error.kind),
                Err(_) => false,
            };
            if !retryable || attempt >= attempts {
                return match outcome {
                    Ok(response) => {
                        self.classify(&response)?;
                        Ok(response)
                    }
                    Err(error) => Err(error),
                };
            }
            let delay = match &outcome {
                Ok(response) => response
                    .retry_after()
                    .map(|value| value.min(self.policy.max_retry_after))
                    .unwrap_or_else(|| self.policy.backoff(attempt)),
                Err(_) => self.policy.backoff(attempt),
            };
            tracing::warn!(
                provider = self.provider,
                attempt,
                attempts,
                delay_ms = delay.as_millis() as u64,
                "retrying a retryable provider failure"
            );
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            attempt += 1;
        }
    }

    /// Send one request without interpreting the status.
    async fn send_once(&self, method: Method, url: &str, body: Option<&Value>) -> Result<ApiResponse> {
        let mut request = self
            .http
            .request(method.clone(), url)
            .header("accept", "application/vnd.github+json");
        if !self.token.is_empty() {
            let mut value = HeaderValue::from_str(&format!("Bearer {}", self.token.expose())).map_err(|_| {
                PragentError::Provider(ProviderError::new(
                    self.provider,
                    ProviderErrorKind::Auth,
                    "the configured credential is not a valid HTTP header value",
                ))
            })?;
            // The header value is sensitive; make sure it is never formatted by accident.
            value.set_sensitive(true);
            request = request.header("authorization", value);
        }
        if let Some(body) = body {
            request = request.json(body);
        }
        let response = request.send().await.map_err(|error| {
            let kind = if error.is_timeout() || error.is_connect() {
                ProviderErrorKind::Transport
            } else if error.is_decode() {
                ProviderErrorKind::Malformed
            } else {
                ProviderErrorKind::Other
            };
            PragentError::Provider(ProviderError::new(
                self.provider,
                kind,
                redact_credentials(format!("request to {} failed: {error}", path_for_log(url))),
            ))
        })?;
        let status = response.status();
        let headers = response.headers().clone();
        let body = response.bytes().await.map_err(|error| {
            PragentError::Provider(ProviderError::new(
                self.provider,
                ProviderErrorKind::Transport,
                redact_credentials(format!("reading the response of {} failed: {error}", path_for_log(url))),
            ))
        })?;
        Ok(ApiResponse {
            status,
            headers,
            body: body.to_vec(),
        })
    }

    /// Turn a non-success status into an error.
    fn classify(&self, response: &ApiResponse) -> Result<()> {
        if response.status.is_success() {
            return Ok(());
        }
        let kind = kind_for_status(response);
        let message = response_message(response);
        Err(PragentError::Provider(
            ProviderError::new(self.provider, kind, message).with_status(response.status.as_u16()),
        ))
    }
}

/// The failure kinds Python retries (`Retrying` around `_get_diff_files`, github_provider.py:684-696).
fn retryable_kind(kind: ProviderErrorKind) -> bool {
    matches!(
        kind,
        ProviderErrorKind::RateLimited | ProviderErrorKind::Server | ProviderErrorKind::Transport
    )
}

/// Map an HTTP status to the `kind` a caller branches on.
pub fn kind_for_status(response: &ApiResponse) -> ProviderErrorKind {
    let message = response.text().to_ascii_lowercase();
    match response.status {
        StatusCode::UNAUTHORIZED => ProviderErrorKind::Auth,
        StatusCode::FORBIDDEN => {
            // A rate-limited 403 looks like a permission failure; `_is_github_rate_limit_error`
            // (github_provider.py:118-134) separates them by message and by headers.
            if response.rate_limit_exhausted()
                || response.retry_after().is_some()
                || message.contains("rate limit")
                || message.contains("abuse detection")
            {
                ProviderErrorKind::RateLimited
            } else {
                ProviderErrorKind::Auth
            }
        }
        StatusCode::NOT_FOUND => ProviderErrorKind::NotFound,
        StatusCode::CONFLICT => ProviderErrorKind::NotReady,
        StatusCode::TOO_MANY_REQUESTS => ProviderErrorKind::RateLimited,
        status if status.is_server_error() => ProviderErrorKind::Server,
        StatusCode::UNPROCESSABLE_ENTITY => ProviderErrorKind::Other,
        _ => ProviderErrorKind::Other,
    }
}

/// A short, credential-free description of a failed response.
fn response_message(response: &ApiResponse) -> String {
    let text = response.text();
    let snippet: String = text.chars().take(500).collect();
    let message = serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|value| value.get("message").and_then(Value::as_str).map(ToOwned::to_owned))
        .unwrap_or(snippet);
    redact_credentials(format!("HTTP {}: {}", response.status.as_u16(), message.trim()))
}

/// Path plus query for a log line; the origin is dropped so a GHE host is not implied to be
/// github.com, and any userinfo in the URL never reaches the log.
fn path_for_log(url: &str) -> String {
    url::Url::parse(url)
        .ok()
        .map(|parsed| {
            let mut path = parsed.path().to_owned();
            if let Some(query) = parsed.query() {
                path.push('?');
                path.push_str(query);
            }
            path
        })
        .unwrap_or_else(|| redact_credentials(url))
}

/// Turn a decoded GraphQL `errors` array into a retry decision.
///
/// Mirrors `_graphql_error_types` (`pr_agent/git_providers/github_provider.py:94-105`): a
/// `RATE_LIMITED` error is retryable, anything else is a hard failure.
pub fn graphql_error_types(response: &Value) -> Vec<Option<String>> {
    match response.get("errors") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) if items.is_empty() => vec![None],
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| item.get("type").and_then(Value::as_str).map(ToOwned::to_owned))
            .collect(),
        Some(_) => vec![None],
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn response(status: u16, headers: &[(&str, &str)], body: &str) -> ApiResponse {
        let mut map = HeaderMap::new();
        for (name, value) in headers {
            map.insert(
                reqwest::header::HeaderName::from_bytes(name.as_bytes()).unwrap(),
                HeaderValue::from_str(value).unwrap(),
            );
        }
        ApiResponse {
            status: StatusCode::from_u16(status).unwrap(),
            headers: map,
            body: body.as_bytes().to_vec(),
        }
    }

    #[test]
    fn token_never_prints_itself() {
        let token = Token::new("ghp_supersecret");
        assert_eq!(format!("{token}"), "<redacted>");
        assert_eq!(format!("{token:?}"), "Token(<redacted>)");
        assert!(!format!("{token:?}").contains("supersecret"));
    }

    #[test]
    fn rate_limited_403_is_distinguished_from_a_permission_403() {
        let limited = response(403, &[("x-ratelimit-remaining", "0")], "{\"message\":\"nope\"}");
        assert_eq!(kind_for_status(&limited), ProviderErrorKind::RateLimited);
        let denied = response(403, &[], "{\"message\":\"Resource not accessible\"}");
        assert_eq!(kind_for_status(&denied), ProviderErrorKind::Auth);
    }

    #[test]
    fn statuses_map_to_the_documented_kinds() {
        assert_eq!(kind_for_status(&response(401, &[], "{}")), ProviderErrorKind::Auth);
        assert_eq!(kind_for_status(&response(404, &[], "{}")), ProviderErrorKind::NotFound);
        assert_eq!(
            kind_for_status(&response(429, &[], "{}")),
            ProviderErrorKind::RateLimited
        );
        assert_eq!(kind_for_status(&response(502, &[], "{}")), ProviderErrorKind::Server);
    }

    #[test]
    fn response_messages_are_redacted_and_short() {
        // A literal token shape trips secret scanning, so the value is assembled here.
        let credential = format!("ghp_{}", "a".repeat(40));
        let payload = format!("{{\"message\":\"Bad credentials for token={credential}\"}}");
        let message = response_message(&response(401, &[], &payload));
        assert!(message.contains("<redacted>"), "{message}");
        assert!(!message.contains(&credential), "{message}");
    }

    #[test]
    fn next_page_url_reads_only_the_next_relation() {
        let page = response(
            200,
            &[(
                "link",
                "<https://api.github.com/repos/o/r/files?page=2>; rel=\"next\", <https://api.github.com/repos/o/r/files?page=9>; rel=\"last\"",
            )],
            "[]",
        );
        assert_eq!(
            page.next_page_url().as_deref(),
            Some("https://api.github.com/repos/o/r/files?page=2")
        );
        assert_eq!(response(200, &[], "[]").next_page_url(), None);
    }

    #[test]
    fn graphql_error_types_match_python() {
        assert!(graphql_error_types(&serde_json::json!({})).is_empty());
        assert_eq!(graphql_error_types(&serde_json::json!({"errors": []})), vec![None]);
        assert_eq!(
            graphql_error_types(&serde_json::json!({"errors": [{"type": "RATE_LIMITED"}, {"message": "x"}]})),
            vec![Some("RATE_LIMITED".to_owned()), None]
        );
    }

    #[test]
    fn backoff_doubles_and_stops_at_the_ceiling() {
        let policy = HttpPolicy {
            base_backoff: Duration::from_secs(1),
            max_backoff: Duration::from_secs(5),
            ..HttpPolicy::default()
        };
        assert_eq!(policy.backoff(1), Duration::from_secs(1));
        assert_eq!(policy.backoff(2), Duration::from_secs(2));
        assert_eq!(policy.backoff(4), Duration::from_secs(5));
    }
}
