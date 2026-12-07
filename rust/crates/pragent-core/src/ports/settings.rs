//! Settings access port.
//!
//! Python reads settings through `get_settings()` and Dynaconf's attribute syntax
//! (`settings.config.model`, `settings.get("pr_reviewer.require_score_review", False)`). The port
//! keeps the dotted-path form so a call site reads the same setting name as its Python
//! counterpart, and it looks into a JSON snapshot so a request can carry its own resolution.

use serde_json::Value;

/// Read-only view over a resolved settings snapshot.
pub trait SettingsView: Send + Sync {
    /// The raw value at a dotted path, for example `pr_reviewer.require_score_review`.
    ///
    /// Lookup is case-insensitive on the section and key, matching Dynaconf's default, which is
    /// why implementations normalise rather than call sites.
    fn raw(&self, dotted_path: &str) -> Option<&Value>;

    /// A string setting.
    fn get_str(&self, dotted_path: &str) -> Option<String> {
        match self.raw(dotted_path)? {
            Value::String(value) => Some(value.clone()),
            Value::Number(number) => Some(number.to_string()),
            Value::Bool(value) => Some(value.to_string()),
            _ => None,
        }
    }

    /// A boolean setting, accepting the string forms a TOML or environment override can carry.
    fn get_bool(&self, dotted_path: &str) -> Option<bool> {
        match self.raw(dotted_path)? {
            Value::Bool(value) => Some(*value),
            Value::String(value) => match value.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" | "on" => Some(true),
                "false" | "0" | "no" | "off" | "none" | "" => Some(false),
                _ => None,
            },
            Value::Number(number) => number.as_i64().map(|value| value != 0),
            _ => None,
        }
    }

    /// A boolean setting with Python's `get(key, default)` fallback.
    fn get_bool_or(&self, dotted_path: &str, default: bool) -> bool {
        self.get_bool(dotted_path).unwrap_or(default)
    }

    /// An integer setting.
    fn get_i64(&self, dotted_path: &str) -> Option<i64> {
        match self.raw(dotted_path)? {
            Value::Number(number) => number.as_i64(),
            Value::String(value) => value.trim().parse().ok(),
            Value::Bool(value) => Some(i64::from(*value)),
            _ => None,
        }
    }

    /// A floating-point setting.
    fn get_f64(&self, dotted_path: &str) -> Option<f64> {
        match self.raw(dotted_path)? {
            Value::Number(number) => number.as_f64(),
            Value::String(value) => value.trim().parse().ok(),
            _ => None,
        }
    }

    /// A list setting, accepting the three shapes Dynaconf can produce.
    ///
    /// A TOML list arrives as an array, a comma-separated override arrives as a string, and an
    /// environment override can arrive as either. Scalars become a one-element list, matching the
    /// Python `_as_list` helper the configuration code relies on.
    fn get_string_list(&self, dotted_path: &str) -> Vec<String> {
        match self.raw(dotted_path) {
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(|item| match item {
                    Value::String(value) => Some(value.clone()),
                    Value::Number(number) => Some(number.to_string()),
                    Value::Bool(value) => Some(value.to_string()),
                    _ => None,
                })
                .collect(),
            Some(Value::String(value)) => value
                .split(',')
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .map(ToOwned::to_owned)
                .collect(),
            Some(Value::Null) | None => Vec::new(),
            Some(other) => vec![other.to_string()],
        }
    }
}
