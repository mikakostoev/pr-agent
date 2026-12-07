//! Value coercion, matching Dynaconf and `pr_agent/algo/setting_utils.py`.
//!
//! A setting arrives as a TOML value, a plain string (an environment override) or a value
//! Dynaconf's TOML parser already turned into an int, a bool or a list. Every reader has to
//! accept all three shapes, so the normalisation lives here rather than at call sites.

use serde_json::{Map, Value};

/// Values Dynaconf's `parse_conf_data` treats as false when reading `AUTO_CAST_FOR_DYNACONF`.
const FALSE_VALUES: [&str; 7] = ["f", "false", "disabled", "0", "off", "no", ""];

/// Mirror of Dynaconf's `boolean_fix`: environment values are exported as `True`/`False`
/// often enough that Dynaconf lowercases exactly those two spellings before TOML parsing.
///
/// Only a bare `True`/`False` is folded, so `"TRUE"` and `"yes"` keep their string form,
/// which is what the Python loader does.
#[must_use]
pub fn boolean_fix(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed == "True" {
        Some("true")
    } else if trimmed == "False" {
        Some("false")
    } else {
        None
    }
}

/// Parse one environment value the way Dynaconf does: try TOML first, keep the string when
/// the value is not valid TOML.
///
/// `AUTO_CAST_FOR_DYNACONF` is honoured, so a deployment that turns casting off gets the raw
/// strings it asked for.
#[must_use]
pub fn parse_env_value(raw: &str) -> Value {
    let cast_enabled = std::env::var("AUTO_CAST_FOR_DYNACONF")
        .map(|value| !FALSE_VALUES.contains(&value.trim().to_ascii_lowercase().as_str()))
        .unwrap_or(true);
    if !cast_enabled {
        return Value::String(raw.to_string());
    }
    let candidate = match boolean_fix(raw) {
        Some(fixed) => fixed.to_string(),
        None => raw.to_string(),
    };
    parse_toml_scalar(&candidate).unwrap_or(Value::String(raw.to_string()))
}

/// Parse a single Dynaconf-castable value by wrapping it in a TOML document.
///
/// `key=0x10`, `key=inf` and `key=2024-01-01` are the interesting cases: Dynaconf runs the
/// value through `tomllib`, so anything TOML accepts arrives typed.
#[must_use]
pub fn parse_toml_scalar(raw: &str) -> Option<Value> {
    let document = toml::from_str::<toml::Value>(&format!("key={raw}")).ok()?;
    let table = document.as_table()?;
    let value = table.get("key")?;
    Some(from_toml(value))
}

/// Convert a parsed TOML value into the JSON shape the rest of the port reads.
///
/// Two TOML shapes have no JSON equivalent: a datetime becomes its RFC 3339 string, and a
/// non-finite float (`inf`/`nan`) keeps its source spelling, because `serde_json` cannot carry
/// it and dropping the value would silently disable the setting.
#[must_use]
pub fn from_toml(value: &toml::Value) -> Value {
    match value {
        toml::Value::String(text) => Value::String(text.clone()),
        toml::Value::Integer(number) => Value::Number((*number).into()),
        toml::Value::Float(number) => {
            serde_json::Number::from_f64(*number).map_or_else(|| Value::String(raw_float(*number)), Value::Number)
        }
        toml::Value::Boolean(flag) => Value::Bool(*flag),
        toml::Value::Datetime(datetime) => Value::String(datetime.to_string()),
        toml::Value::Array(items) => Value::Array(items.iter().map(from_toml).collect()),
        toml::Value::Table(table) => {
            let mut object = Map::new();
            for (key, item) in table {
                object.insert(key.clone(), from_toml(item));
            }
            Value::Object(object)
        }
    }
}

/// Render a float that JSON cannot carry (`inf`, `-inf`, `nan`) with its TOML spelling.
fn raw_float(number: f64) -> String {
    if number.is_nan() {
        "nan".to_string()
    } else if number.is_sign_negative() {
        "-inf".to_string()
    } else {
        "inf".to_string()
    }
}

/// Mirror of `setting_utils._as_bool_setting`.
///
/// Accepts a real bool, the integers 0/1, and the string spellings a TOML or environment
/// override carries. Anything else falls back to `default`, which is what Python warns about
/// and then ignores.
#[must_use]
pub fn as_bool(value: &Value, default: bool) -> bool {
    match value {
        Value::Bool(flag) => *flag,
        Value::Number(number) => match number.as_i64() {
            Some(0) => false,
            Some(1) => true,
            _ => default,
        },
        Value::String(text) => match text.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => true,
            "false" | "0" | "no" | "off" => false,
            _ => default,
        },
        _ => default,
    }
}

/// Mirror of `setting_utils.normalize_setting_list`.
///
/// A plain string becomes a one-element list unless the caller asks for comma splitting,
/// which is the shape a `SECTION__KEY=a,b` environment override produces.
#[must_use]
pub fn normalize_setting_list(value: &Value, split_commas: bool) -> Vec<Value> {
    match value {
        Value::Null => Vec::new(),
        Value::String(text) if text.is_empty() => Vec::new(),
        Value::String(text) if split_commas => text
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(|item| Value::String(item.to_string()))
            .collect(),
        Value::String(_) => vec![value.clone()],
        Value::Array(items) => items.clone(),
        other => vec![other.clone()],
    }
}

/// The same list, rendered as strings, for the many call sites that only read names.
#[must_use]
pub fn string_list(value: &Value, split_commas: bool) -> Vec<String> {
    normalize_setting_list(value, split_commas)
        .iter()
        .map(|item| match item {
            Value::String(text) => text.clone(),
            other => other.to_string(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_values_are_parsed_like_dynaconf() {
        assert_eq!(parse_env_value("false"), Value::Bool(false));
        assert_eq!(parse_env_value("True"), Value::Bool(true));
        assert_eq!(parse_env_value("TRUE"), Value::String("TRUE".into()));
        assert_eq!(parse_env_value("42"), Value::from(42));
        assert_eq!(parse_env_value("3.5"), serde_json::json!(3.5));
        assert_eq!(parse_env_value(r#"["a","b"]"#), serde_json::json!(["a", "b"]));
        assert_eq!(parse_env_value("[a, b]"), Value::String("[a, b]".into()));
        assert_eq!(parse_env_value("a,b"), Value::String("a,b".into()));
        assert_eq!(parse_env_value(""), Value::String(String::new()));
        assert_eq!(parse_env_value("none"), Value::String("none".into()));
        assert_eq!(parse_env_value("0x10"), Value::from(16));
        assert_eq!(parse_env_value("1_000"), Value::from(1000));
    }

    #[test]
    fn non_finite_floats_keep_their_spelling() {
        // `serde_json` cannot represent inf/nan, so the setting stays readable as text.
        assert_eq!(parse_env_value("inf"), Value::String("inf".into()));
        assert_eq!(parse_env_value("2024-01-01"), Value::String("2024-01-01".into()));
    }

    #[test]
    fn booleans_accept_the_string_forms() {
        assert!(as_bool(&Value::String("yes".into()), false));
        assert!(!as_bool(&Value::String(" OFF ".into()), true));
        assert!(as_bool(&serde_json::json!(2), true));
        assert!(!as_bool(&Value::Null, false));
    }

    #[test]
    fn lists_replace_and_split() {
        assert_eq!(string_list(&serde_json::json!(["a", "b"]), true), vec!["a", "b"]);
        assert_eq!(string_list(&Value::String("a,b".into()), true), vec!["a", "b"]);
        assert_eq!(string_list(&Value::String("a,b".into()), false), vec!["a,b"]);
        assert!(string_list(&Value::Null, true).is_empty());
        assert_eq!(string_list(&Value::from(3), true), vec!["3"]);
    }
}
