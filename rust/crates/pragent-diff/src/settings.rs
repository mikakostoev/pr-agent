//! Python-shaped helpers for values that arrive from configuration.
//!
//! Settings reach the port as [`serde_json::Value`] (a Dynaconf snapshot) or as `&str`. Python
//! coerces those values with helpers such as `normalize_setting_list` and `_as_bool_setting`;
//! these are the same helpers, so a setting that is a TOML list, a plain string or an
//! environment value parsed as an integer behaves the way the Python tree behaves.

use serde_json::Value;

/// Python truthiness of a configuration value.
///
/// A missing value, `null`, `false`, `0`, `""`, an empty array and an empty object are falsy.
#[must_use]
pub fn python_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => number.as_f64().is_some_and(|number| number != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(entries)) => !entries.is_empty(),
    }
}

/// `str(value)` as Python renders a scalar, used where the Python code calls `str()` on a
/// setting element before comparing it.
#[must_use]
pub fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Bool(flag) => {
            if *flag {
                "True".to_owned()
            } else {
                "False".to_owned()
            }
        }
        Value::Null => "None".to_owned(),
        Value::Number(number) => number.to_string(),
        other => other.to_string(),
    }
}

/// `normalize_setting_list`: a falsy value is empty, a string is one item, a list keeps its
/// items and a scalar becomes a one-item list.
///
/// With `split_commas` a plain string is split on commas, matching the call sites that accept
/// a `--flag=a,b` override.
#[must_use]
pub fn normalize_setting_list(value: Option<&Value>, split_commas: bool) -> Vec<Value> {
    if !python_truthy(value) {
        return Vec::new();
    }
    match value {
        Some(Value::String(text)) if split_commas => text
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(|item| Value::String(item.to_owned()))
            .collect(),
        Some(Value::Array(items)) => items.clone(),
        Some(other) => vec![other.clone()],
        None => Vec::new(),
    }
}

/// `normalize_setting_list` narrowed to the strings the diff code compares.
#[must_use]
pub fn normalize_setting_strings(value: Option<&Value>, split_commas: bool) -> Vec<String> {
    normalize_setting_list(value, split_commas)
        .iter()
        .map(python_str)
        .collect()
}

/// `_as_bool_setting`: accept a bool, an integer `0`/`1`, and the string forms a TOML or
/// environment override can carry; anything else falls back to `default`.
#[must_use]
pub fn as_bool_setting(value: Option<&Value>, default: bool) -> bool {
    match value {
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => match number.as_i64() {
            Some(0) => false,
            Some(1) => true,
            _ => default,
        },
        Some(Value::String(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => true,
            "false" | "0" | "no" | "off" => false,
            _ => default,
        },
        _ => default,
    }
}

/// Python's `str.strip()`: `char::is_whitespace` plus the four separators Python's `str.isspace`
/// also accepts (`\x1c`–`\x1f`), which Unicode does not classify as whitespace.
#[must_use]
pub fn python_strip(text: &str) -> &str {
    text.trim_matches(is_python_space)
}

/// Python's `str.isspace()` for one character.
#[must_use]
pub fn is_python_space(character: char) -> bool {
    character.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&character)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalize_keeps_a_string_whole_unless_commas_are_split() {
        let value = json!(".md,.txt");
        assert_eq!(normalize_setting_strings(Some(&value), false), [".md,.txt"]);
        assert_eq!(normalize_setting_strings(Some(&value), true), [".md", ".txt"]);
    }

    #[test]
    fn normalize_treats_falsy_values_as_empty() {
        assert!(normalize_setting_list(Some(&json!(null)), false).is_empty());
        assert!(normalize_setting_list(Some(&json!("")), false).is_empty());
        assert!(normalize_setting_list(Some(&json!(0)), false).is_empty());
        assert!(normalize_setting_list(None, false).is_empty());
        assert_eq!(normalize_setting_list(Some(&json!(42)), false), [json!(42)]);
    }

    #[test]
    fn bool_setting_accepts_environment_strings() {
        assert!(as_bool_setting(Some(&json!("TRUE")), false));
        assert!(!as_bool_setting(Some(&json!("off")), true));
        assert!(as_bool_setting(Some(&json!(1)), false));
        assert!(as_bool_setting(Some(&json!("maybe")), true));
    }

    #[test]
    fn python_str_matches_python_scalars() {
        assert_eq!(python_str(&json!(true)), "True");
        assert_eq!(python_str(&json!(7)), "7");
        assert_eq!(python_str(&json!(null)), "None");
    }

    #[test]
    fn python_strip_accepts_file_separators() {
        assert_eq!(python_strip("\u{1c}line\u{1f}"), "line");
    }
}
