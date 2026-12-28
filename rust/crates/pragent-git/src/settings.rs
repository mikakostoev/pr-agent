//! Settings this crate reads, and the test double used to pin them.
//!
//! Every value comes from the `SettingsView` port (`pragent-config` in a real run), never from
//! `std::env`, so a request carries its own resolution. The dotted paths and defaults are the
//! ones in `pr_agent/settings/configuration.toml`.

use std::collections::BTreeMap;
use std::time::Duration;

use pragent_core::ports::SettingsView;
use serde_json::{Value, json};

/// Host-only timeout for one HTTP attempt, in seconds (`config.http_timeout` in the brief).
///
/// Python reads `config.http_request_timeout`, defaults to 60 s and caps the value at 600 s
/// (`pr_agent/git_providers/request_timeout.py:6-25`).
pub const DEFAULT_HTTP_REQUEST_TIMEOUT_SECS: f64 = 60.0;
/// Ceiling Python applies to `config.http_request_timeout`.
pub const MAX_HTTP_REQUEST_TIMEOUT_SECS: f64 = 600.0;
/// Attempts Python uses when `github.ratelimit_retries` is unusable
/// (`pr_agent/git_providers/github_provider.py:660-676`).
pub const DEFAULT_RATELIMIT_RETRIES: u32 = 5;
/// Upper bound used when configuration asks for unbounded retries.
///
/// Python accepts a negative `github.ratelimit_retries` as "retry forever"
/// (`stop_never`). The port never loops without a bound, so the value becomes this cap and the
/// caller sees a warning instead of a hang.
pub const MAX_RETRY_ATTEMPTS: u32 = 100;

/// The host HTTP timeout, following Python's validation and clamping.
pub fn http_request_timeout(settings: &dyn SettingsView) -> Duration {
    let raw = settings.get_f64("config.http_request_timeout");
    let seconds = match raw {
        Some(value) if value.is_finite() && value > 0.0 => value.min(MAX_HTTP_REQUEST_TIMEOUT_SECS),
        Some(value) if value.is_finite() => {
            tracing::warn!(
                value,
                "Ignoring invalid config.http_request_timeout, using {}",
                DEFAULT_HTTP_REQUEST_TIMEOUT_SECS
            );
            DEFAULT_HTTP_REQUEST_TIMEOUT_SECS
        }
        Some(_) => {
            tracing::warn!(
                "config.http_request_timeout is not finite, using {}",
                DEFAULT_HTTP_REQUEST_TIMEOUT_SECS
            );
            DEFAULT_HTTP_REQUEST_TIMEOUT_SECS
        }
        None => DEFAULT_HTTP_REQUEST_TIMEOUT_SECS,
    };
    Duration::from_secs_f64(seconds)
}

/// Total attempts for a retryable provider failure, from `github.ratelimit_retries`.
pub fn ratelimit_retries(settings: &dyn SettingsView) -> u32 {
    let Some(raw) = settings.get_f64("github.ratelimit_retries") else {
        return DEFAULT_RATELIMIT_RETRIES;
    };
    if !raw.is_finite() || raw.fract() != 0.0 {
        tracing::warn!("Invalid github.ratelimit_retries; using default {DEFAULT_RATELIMIT_RETRIES} attempts.");
        return DEFAULT_RATELIMIT_RETRIES;
    }
    if raw <= 0.0 {
        tracing::warn!(
            "github.ratelimit_retries is not positive; capping attempts at {MAX_RETRY_ATTEMPTS} instead of retrying forever."
        );
        return MAX_RETRY_ATTEMPTS;
    }
    raw.min(f64::from(MAX_RETRY_ATTEMPTS)) as u32
}

/// `github.base_url`, defaulting to the public API.
pub fn github_base_url(settings: &dyn SettingsView) -> String {
    settings
        .get_str("github.base_url")
        .map(|value| value.trim_end_matches('/').to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "https://api.github.com".to_owned())
}

/// Whether a progress comment ("Preparing review…") may be published.
pub fn publish_output_progress(settings: &dyn SettingsView) -> bool {
    settings.get_bool_or("config.publish_output_progress", true)
}

/// The markdown body length GitHub accepts in a comment or description.
pub const MAX_COMMENT_CHARS: usize = 65_000;
/// The longest pull-request title GitHub accepts (`github_provider.py:75`).
pub const MAX_PR_TITLE_CHARS: usize = 256;

/// An in-memory [`SettingsView`] for tests and for a host that has nothing else.
///
/// It is a lookup table, not a configuration resolver: no layering, no environment, no
/// per-repository merge. Real resolution stays in `pragent-config`; this exists so a provider
/// can be constructed in a unit test without one.
#[derive(Debug, Clone, Default)]
pub struct StaticSettings {
    values: BTreeMap<String, Value>,
}

impl StaticSettings {
    /// An empty view: every lookup returns `None`, so every default applies.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert one dotted path.
    #[must_use]
    pub fn with(mut self, dotted_path: &str, value: Value) -> Self {
        self.set(dotted_path, value);
        self
    }

    /// Insert one dotted path in place.
    pub fn set(&mut self, dotted_path: &str, value: Value) {
        self.values.insert(dotted_path.to_ascii_lowercase(), value);
    }

    /// Convenience for the common scalar shapes.
    #[must_use]
    pub fn with_str(self, dotted_path: &str, value: impl Into<String>) -> Self {
        self.with(dotted_path, json!(value.into()))
    }

    /// Convenience for an integer setting.
    #[must_use]
    pub fn with_i64(self, dotted_path: &str, value: i64) -> Self {
        self.with(dotted_path, json!(value))
    }

    /// Convenience for a boolean setting.
    #[must_use]
    pub fn with_bool(self, dotted_path: &str, value: bool) -> Self {
        self.with(dotted_path, json!(value))
    }
}

impl SettingsView for StaticSettings {
    fn raw(&self, dotted_path: &str) -> Option<&Value> {
        self.values.get(&dotted_path.to_ascii_lowercase())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn timeout_defaults_and_clamps() {
        assert_eq!(
            http_request_timeout(&StaticSettings::new()),
            Duration::from_secs_f64(60.0)
        );
        let settings = StaticSettings::new().with_i64("config.http_request_timeout", 1000);
        assert_eq!(http_request_timeout(&settings), Duration::from_secs(600));
        let settings = StaticSettings::new().with_i64("config.http_request_timeout", 0);
        assert_eq!(http_request_timeout(&settings), Duration::from_secs(60));
    }

    #[test]
    fn retry_attempts_follow_python_validation() {
        assert_eq!(ratelimit_retries(&StaticSettings::new()), DEFAULT_RATELIMIT_RETRIES);
        assert_eq!(
            ratelimit_retries(&StaticSettings::new().with_i64("github.ratelimit_retries", 3)),
            3
        );
        // Dynaconf parses an environment override into a string; Python accepts the integer string.
        assert_eq!(
            ratelimit_retries(&StaticSettings::new().with_str("github.ratelimit_retries", "2")),
            2
        );
        assert_eq!(
            ratelimit_retries(&StaticSettings::new().with_i64("github.ratelimit_retries", -1)),
            MAX_RETRY_ATTEMPTS
        );
    }

    #[test]
    fn base_url_loses_its_trailing_slash() {
        let settings = StaticSettings::new().with_str("github.base_url", "https://ghe.example/api/v3/");
        assert_eq!(github_base_url(&settings), "https://ghe.example/api/v3");
    }
}
