//! Tracing initialisation, matching `pr_agent/log.py`.
//!
//! The Python code reads `config.log_level` and emits one log line per event with a request id.
//! The Rust port keeps the level configurable through the same setting and adds the two things
//! Python gets from `logging` for free: a structured (JSON) form for machines and a
//! `REQUEST_ID`-style span field that follows the async call chain.

use std::sync::OnceLock;

use pragent_core::ports::SettingsView;
use pragent_core::{PragentError, Result};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::fmt::format::FmtSpan;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// Default level when `config.log_level` is missing or not a valid filter.
pub const DEFAULT_LEVEL: &str = "INFO";

/// How to install the subscriber.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TracingConfig {
    /// A [`tracing_subscriber::EnvFilter`] directive, for example `INFO` or
    /// `pragent_config=debug,info`. Taken from `config.log_level`.
    pub level: String,
    /// Emit JSON lines instead of a human-readable format.
    pub json: bool,
    /// Emit a span event on enter and exit, which is how a request's lifetime becomes visible.
    pub span_events: bool,
    /// Include the target (module path) in the output.
    pub with_target: bool,
}

impl Default for TracingConfig {
    fn default() -> Self {
        Self {
            level: DEFAULT_LEVEL.to_string(),
            json: false,
            span_events: false,
            with_target: true,
        }
    }
}

impl TracingConfig {
    /// Build from resolved settings.
    ///
    /// `config.log_level` arrives as a string in `configuration.toml`; a non-string value is
    /// turned into its textual form so a numeric level in an environment override still works.
    #[must_use]
    pub fn from_settings(settings: &dyn SettingsView) -> Self {
        let level = settings
            .get_str("config.log_level")
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| DEFAULT_LEVEL.to_string());
        Self {
            level,
            ..Self::default()
        }
    }

    /// Emit JSON lines.
    #[must_use]
    pub fn with_json(mut self, json: bool) -> Self {
        self.json = json;
        self
    }

    /// Record span enter and exit events.
    #[must_use]
    pub fn with_span_events(mut self, span_events: bool) -> Self {
        self.span_events = span_events;
        self
    }

    /// The filter this configuration resolves to, falling back to [`DEFAULT_LEVEL`].
    #[must_use]
    pub fn env_filter(&self) -> EnvFilter {
        EnvFilter::try_new(&self.level)
            .or_else(|_| EnvFilter::try_new(DEFAULT_LEVEL))
            .unwrap_or_else(|_| EnvFilter::new("info"))
    }
}

/// Whether a subscriber is already installed, so a second call reports instead of panicking.
static INSTALLED: OnceLock<()> = OnceLock::new();

/// Install the process-wide tracing subscriber.
///
/// # Errors
///
/// Returns [`PragentError::Config`] when a subscriber is already installed: the Python code keeps
/// its logger as a module global, and the Rust equivalent must not silently replace one that a
/// test or an embedding application set up.
pub fn init_tracing(config: &TracingConfig) -> Result<()> {
    if INSTALLED.get().is_some() {
        return Err(PragentError::Config(
            "a tracing subscriber is already installed".to_string(),
        ));
    }
    let filter = config.env_filter();
    let span_events = if config.span_events {
        FmtSpan::ENTER | FmtSpan::EXIT
    } else {
        FmtSpan::NONE
    };
    let registry = tracing_subscriber::registry().with(filter);
    let result = if config.json {
        registry
            .with(
                tracing_subscriber::fmt::layer()
                    .json()
                    .with_target(config.with_target)
                    .with_span_events(span_events),
            )
            .try_init()
    } else {
        registry
            .with(
                tracing_subscriber::fmt::layer()
                    .with_target(config.with_target)
                    .with_span_events(span_events),
            )
            .try_init()
    };
    result.map_err(|error| PragentError::Config(format!("could not install the tracing subscriber: {error}")))?;
    let _ = INSTALLED.set(());
    Ok(())
}

/// Install a subscriber from resolved settings, if no other initialisation is configured.
///
/// # Errors
///
/// As [`init_tracing`].
pub fn init_from_settings(settings: &dyn SettingsView) -> Result<()> {
    init_tracing(&TracingConfig::from_settings(settings))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    /// A minimal view, so this crate keeps no dependency on the settings crate.
    struct Settings(Value);

    impl SettingsView for Settings {
        fn raw(&self, dotted_path: &str) -> Option<&Value> {
            let mut current = &self.0;
            for segment in dotted_path.split('.') {
                current = current.as_object()?.get(segment)?;
            }
            Some(current)
        }
    }

    #[test]
    fn the_level_comes_from_settings() {
        let settings = Settings(json!({"config": {"log_level": "debug"}}));
        let config = TracingConfig::from_settings(&settings);
        assert_eq!(config.level, "debug");
        assert!(!config.json);
    }

    #[test]
    fn a_missing_or_blank_level_falls_back_to_info() {
        let missing = Settings(json!({"config": {}}));
        assert_eq!(TracingConfig::from_settings(&missing).level, DEFAULT_LEVEL);
        let blank = Settings(json!({"config": {"log_level": "  "}}));
        assert_eq!(TracingConfig::from_settings(&blank).level, DEFAULT_LEVEL);
    }

    #[test]
    fn an_unparsable_filter_degrades_instead_of_failing() {
        let config = TracingConfig {
            level: "not a filter!!".to_string(),
            ..TracingConfig::default()
        };
        // Building the filter must not panic; the fallback keeps logging on.
        let _ = config.env_filter();
    }

    #[test]
    fn installing_twice_reports_instead_of_panicking() {
        // The static is process-wide, so only assert the shape of the outcome.
        let config = TracingConfig::default();
        let _first = init_tracing(&config);
        assert!(matches!(init_tracing(&config), Err(PragentError::Config(_))));
    }
}
