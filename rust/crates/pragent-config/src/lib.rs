//! Settings resolution for the Rust PR-Agent.
//!
//! The port keeps Python's settings *names* and *files*: `pr_agent/settings/configuration.toml`
//! stays the only copy of the defaults, a repository's `.pr_agent.toml` is read from the
//! repository, and `SECTION__KEY` environment variables arrive in the same Dynaconf form. What
//! changes is how the result is held: [`SettingsSnapshot`] is an immutable `Arc`-backed tree that
//! implements [`pragent_core::ports::SettingsView`], so a request carries its own resolution and
//! two concurrent webhooks cannot observe each other's repository settings.
//!
//! ```
//! use pragent_config::{Origin, SettingsResolver};
//! use pragent_core::ports::SettingsView;
//!
//! let resolution = SettingsResolver::empty()
//!     .with_repository_toml(Origin::repository(), "[config]\nmodel = \"gpt\"\n")
//!     .resolve()
//!     .expect("an in-memory resolution cannot fail");
//! assert_eq!(
//!     resolution.settings().get_str("config.model").as_deref(),
//!     Some("gpt")
//! );
//! ```
//!
//! Three rules from the Python tree are load-bearing and are enforced here, not at call sites:
//!
//! - **Containment.** A repository or per-directory file may not set a host-only key. Such a key
//!   is dropped and reported in [`Resolution::diagnostics`]; it is never silently applied.
//! - **Replacement, not accumulation.** Overlapping list and dict values are replaced, so a
//!   repository cannot grow a host list by appending to it.
//! - **No secrets in logs.** Diagnostics carry setting *names* only, and
//!   [`security::is_secret_key`] is the single place that decides whether a name marks a value as
//!   a credential.

#![cfg_attr(test, allow(clippy::unwrap_used))]

pub mod coerce;
mod merge;
pub mod resolver;
pub mod secrets;
pub mod security;
pub mod snapshot;
pub mod source;

use pragent_core::ports::SettingsView;
use serde_json::Value;

pub use coerce::{as_bool, normalize_setting_list, parse_env_value, string_list};
pub use resolver::{Diagnostic, Origin, Resolution, SettingsResolver, resolve_default};
pub use secrets::{Secrets, secret_files};
pub use security::{
    CLI_HOST_ONLY_KEYS_BY_SECTION, MAX_TOML_SIZE_IN_BYTES, REPO_OVERRIDABLE_KEYS_BY_HOST_SECTION, Rejection,
    SettingsScope, canonical_setting_name, is_cli_host_only_key, is_repo_host_only_key, is_secret_key, sanitize,
    should_skip_config_key, validate_file_security,
};
pub use snapshot::SettingsSnapshot;
pub use source::{DATA_DIR_ENV, EnvSource, FixedEnv, ProcessEnv, resolve_data_dir};

/// The bot display name used when nothing valid is configured, matching Python's default.
pub const DEFAULT_BOT_DISPLAY_NAME: &str = "PR-Agent";

/// Longest accepted `config.bot_display_name`, matching Python's ceiling.
pub const MAX_BOT_DISPLAY_NAME_LENGTH: usize = 80;

/// Return a configured display name, falling back to the default for an invalid value.
///
/// A value that is not a string, is empty after trimming, is longer than
/// [`MAX_BOT_DISPLAY_NAME_LENGTH`], spans several lines or contains a control character is
/// replaced by [`DEFAULT_BOT_DISPLAY_NAME`]. The Python helper logs a warning; the caller here
/// owns the log line, so this function stays pure.
#[must_use]
pub fn resolve_bot_display_name(value: Option<&Value>) -> String {
    let Some(Value::String(text)) = value else {
        return DEFAULT_BOT_DISPLAY_NAME.to_string();
    };
    let trimmed = text.trim();
    let acceptable = !trimmed.is_empty()
        && trimmed.chars().count() <= MAX_BOT_DISPLAY_NAME_LENGTH
        && !text.contains(['\n', '\r'])
        && !text
            .chars()
            .any(|character| character < '\u{20}' || ('\u{7f}'..='\u{9f}').contains(&character));
    if acceptable {
        trimmed.to_string()
    } else {
        DEFAULT_BOT_DISPLAY_NAME.to_string()
    }
}

/// `config.bot_display_name`, or the default.
#[must_use]
pub fn bot_display_name(settings: &dyn SettingsView) -> String {
    resolve_bot_display_name(settings.raw("config.bot_display_name"))
}

/// `config.verbosity_level` as an integer, falling back to the quietest level.
///
/// A quoted number in a settings file would otherwise raise in the middle of a command, so a
/// value that cannot be read as an integer becomes `0`, which is what the Python helper does.
#[must_use]
pub fn verbosity_level(settings: &dyn SettingsView) -> i64 {
    settings.get_i64("config.verbosity_level").unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn bot_display_name_follows_the_python_rules() {
        assert_eq!(
            resolve_bot_display_name(Some(&json!("  My Bot "))),
            "My Bot".to_string()
        );
        assert_eq!(resolve_bot_display_name(Some(&json!(""))), DEFAULT_BOT_DISPLAY_NAME);
        assert_eq!(resolve_bot_display_name(Some(&json!("a\nb"))), DEFAULT_BOT_DISPLAY_NAME);
        assert_eq!(
            resolve_bot_display_name(Some(&json!("x".repeat(MAX_BOT_DISPLAY_NAME_LENGTH + 1)))),
            DEFAULT_BOT_DISPLAY_NAME
        );
        assert_eq!(resolve_bot_display_name(None), DEFAULT_BOT_DISPLAY_NAME);
        assert_eq!(resolve_bot_display_name(Some(&json!(3))), DEFAULT_BOT_DISPLAY_NAME);
    }

    #[test]
    fn verbosity_level_tolerates_a_quoted_number() {
        let snapshot = SettingsSnapshot::new(json!({"config": {"verbosity_level": "2"}}));
        assert_eq!(verbosity_level(&snapshot), 2);
        let quoted = SettingsSnapshot::new(json!({"config": {"verbosity_level": "loud"}}));
        assert_eq!(verbosity_level(&quoted), 0);
        let missing = SettingsSnapshot::new(json!({}));
        assert_eq!(verbosity_level(&missing), 0);
    }

    #[test]
    fn the_default_bot_name_is_used_when_unset() {
        let snapshot = SettingsSnapshot::new(json!({"config": {}}));
        assert_eq!(bot_display_name(&snapshot), DEFAULT_BOT_DISPLAY_NAME);
    }
}
