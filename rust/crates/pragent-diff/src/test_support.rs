//! A settings snapshot built from JSON, for the crate's own tests.
//!
//! `pragent-config` owns the real implementation; the diff crate only needs the frozen
//! [`SettingsView`] shape, so tests construct one directly instead of depending on a peer crate.

use pragent_core::ports::SettingsView;
use serde_json::Value;

/// A settings view over a JSON document, with Dynaconf's case-insensitive dotted lookup.
#[derive(Debug, Clone)]
pub(crate) struct JsonSettings {
    value: Value,
}

/// Build a settings view from a JSON document.
pub(crate) fn settings_from(value: Value) -> JsonSettings {
    JsonSettings { value }
}

impl SettingsView for JsonSettings {
    fn raw(&self, dotted_path: &str) -> Option<&Value> {
        let mut current = &self.value;
        for segment in dotted_path.split('.') {
            let entries = current.as_object()?;
            current = match entries.get(segment) {
                Some(value) => value,
                None => entries
                    .iter()
                    .find(|(key, _)| key.eq_ignore_ascii_case(segment))
                    .map(|(_, value)| value)?,
            };
        }
        Some(current)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn dotted_lookup_is_case_insensitive() {
        let settings = settings_from(json!({"Config": {"MODEL": "gpt-4o"}}));
        assert_eq!(settings.get_str("config.model").as_deref(), Some("gpt-4o"));
        assert_eq!(settings.raw("config.missing"), None);
        assert_eq!(settings.get_i64("config.model"), None);
    }
}
