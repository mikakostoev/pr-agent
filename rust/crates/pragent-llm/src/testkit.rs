//! An in-memory [`SettingsView`] over a JSON snapshot.
//!
//! `pragent-config` owns the real implementation; this one exists so the crate's tests and any
//! embedder can drive the model layer from a literal, without a Dynaconf-compatible loader. It
//! keeps the two properties the port promises: case-insensitive lookup on every segment, and the
//! Dynaconf dotted-path shape (`config.model`, `pr_reviewer.require_score_review`).

use std::collections::BTreeMap;

use pragent_core::ports::SettingsView;
use serde_json::Value;

/// A settings view backed by one JSON object.
#[derive(Debug, Clone, Default)]
pub struct JsonSettings {
    root: Value,
    /// Flattened lowercase dotted paths, built once so lookup stays O(1) per call.
    flat: BTreeMap<String, Value>,
}

impl JsonSettings {
    /// Build a view from a JSON object; anything else is treated as an empty snapshot.
    pub fn new(root: Value) -> Self {
        let mut flat = BTreeMap::new();
        Self::flatten("", &root, &mut flat);
        Self { root, flat }
    }

    /// The JSON the view was built from.
    pub fn root(&self) -> &Value {
        &self.root
    }

    fn flatten(prefix: &str, value: &Value, out: &mut BTreeMap<String, Value>) {
        let Value::Object(map) = value else {
            return;
        };
        for (key, child) in map {
            let path = if prefix.is_empty() {
                key.to_ascii_lowercase()
            } else {
                format!("{prefix}.{}", key.to_ascii_lowercase())
            };
            out.insert(path.clone(), child.clone());
            Self::flatten(&path, child, out);
        }
    }
}

impl SettingsView for JsonSettings {
    fn raw(&self, dotted_path: &str) -> Option<&Value> {
        let key = dotted_path.trim().to_ascii_lowercase();
        self.flat.get(&key)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn lookup_is_case_insensitive_on_every_segment() {
        let view = JsonSettings::new(json!({"Config": {"Model": "gpt-4o"}}));
        assert_eq!(view.get_str("config.model").unwrap(), "gpt-4o");
        assert_eq!(view.get_str("CONFIG.MODEL").unwrap(), "gpt-4o");
    }

    #[test]
    fn lists_arrive_in_every_dynaconf_shape() {
        let view = JsonSettings::new(json!({"config": {"fallback_models": ["a", "b"]}}));
        assert_eq!(view.get_string_list("config.fallback_models"), vec!["a", "b"]);
        let view = JsonSettings::new(json!({"config": {"fallback_models": "a, b"}}));
        assert_eq!(view.get_string_list("config.fallback_models"), vec!["a", "b"]);
    }

    #[test]
    fn missing_paths_return_none() {
        let view = JsonSettings::new(json!({"config": {}}));
        assert!(view.raw("config.model").is_none());
    }
}
