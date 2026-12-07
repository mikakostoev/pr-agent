//! Telemetry for the Rust PR-Agent: tracing setup, the metrics facade, and opt-in OTLP export.
//!
//! The Python `pr_agent/telemetry` package configures an OpenTelemetry meter provider, a tracer
//! provider, a Prometheus scrape endpoint and a multiprocess state directory. This crate is
//! deliberately narrower for wave 1:
//!
//! | Concern | State |
//! |---|---|
//! | `tracing` subscriber, `config.log_level` | done ([`logging`]) |
//! | `pr_agent.commands`, `pr_agent.ai_calls`, `pr_agent.tokens` counters | done ([`metrics`]) |
//! | OTLP/JSON export with `OTEL.*` validation | behind the off-by-default `otlp` feature ([`otlp`]) |
//! | Prometheus exporter, scrape server, multiprocess state files | not in this wave |
//! | AWS/GCP secret managers | not in this wave |
//!
//! The counters keep the Python labels but not the Python transport: a command records into an
//! in-process map and an exporter walks [`Metrics::snapshot`]. That keeps a command free of an
//! exporter, a collector and an async runtime, and lets a test assert exactly which metrics a
//! command emitted.
//!
//! ```
//! use pragent_telemetry::{Metrics, TokenType};
//!
//! let metrics = Metrics::new();
//! metrics.record_command("review", "github");
//! metrics.record_tokens("review", "github", false, TokenType::Input, 128);
//! assert_eq!(metrics.snapshot().total(pragent_telemetry::CounterName::Tokens), 128);
//! ```

#![cfg_attr(test, allow(clippy::unwrap_used))]

pub mod logging;
pub mod metrics;
#[cfg(feature = "otlp")]
pub mod otlp;

pub use logging::{DEFAULT_LEVEL, TracingConfig, init_from_settings, init_tracing};
pub use metrics::{
    AI_CALLS_COUNTER, COMMANDS_COUNTER, Counter, CounterName, Labels, Metrics, MetricsSnapshot, TOKENS_COUNTER,
    TokenType, TokenUsage,
};
#[cfg(feature = "otlp")]
pub use otlp::{
    ExporterType, OtlpExporter, OtlpProtocol, OtlpTransport, Resource, TelemetryConfig, metrics_payload, parse_headers,
    signal_endpoint, telemetry_config,
};

#[cfg(feature = "otlp")]
use pragent_core::ports::SettingsView;

/// Read a boolean setting through the port, tolerating the string forms an override can carry.
///
/// Kept private: it exists so the OTLP feature module does not have to reach into the settings
/// crate for one coercion.
#[cfg(feature = "otlp")]
fn metrics_bool(settings: &dyn SettingsView, dotted_path: &str, default: bool) -> bool {
    settings.get_bool_or(dotted_path, default)
}

/// Redact a setting value for a log line.
///
/// A name that mentions a credential is replaced with `"***"`; anything else is rendered as its
/// text. Callers must pass the *key* as well as the value, because the value alone cannot be
/// classified, and this is the only function in the telemetry crate that touches both.
#[must_use]
pub fn redact(key: &str, value: &serde_json::Value) -> String {
    if pragent_config_key_is_secret(key) {
        return "***".to_string();
    }
    match value {
        serde_json::Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// Whether a setting name marks its value as a credential.
///
/// This repeats the settings crate's rule rather than depending on that crate, so telemetry stays
/// usable by a service that only logs.
fn pragent_config_key_is_secret(key: &str) -> bool {
    let lowered = key.trim().to_lowercase();
    ["key", "secret", "token", "private", "password"]
        .iter()
        .any(|part| lowered.contains(part))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn redaction_follows_the_key_name() {
        assert_eq!(redact("openai.key", &json!("sk-abc")), "***");
        assert_eq!(redact("gitlab.personal_access_token", &json!("glpat")), "***");
        assert_eq!(redact("config.model", &json!("gpt")), "gpt");
        // A name that mentions a token is redacted even when the value is a bound, matching
        // `should_skip_config_key` in the settings crate: the name alone decides.
        assert_eq!(redact("config.max_model_tokens", &json!(256000)), "***");
        assert_eq!(redact("config.verbosity_level", &json!(2)), "2");
    }

    #[test]
    fn the_instrument_names_match_the_python_meter() {
        assert_eq!(COMMANDS_COUNTER, "pr_agent.commands");
        assert_eq!(AI_CALLS_COUNTER, "pr_agent.ai_calls");
        assert_eq!(TOKENS_COUNTER, "pr_agent.tokens");
    }
}
