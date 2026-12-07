//! Parity against the YAML-repair cases recorded from the Python implementation.
//!
//! `rust/fixtures/yaml_repair.json` is produced by `scripts/parity/record.py` from
//! `pr_agent.algo.utils`, so a difference here is a porting bug, not a preference.

use pragent_prompt::yaml::{LoadYamlOptions, TryFixYamlOptions, load_yaml_with, try_fix_yaml_with};
use serde_json::Value;

fn fixtures() -> Value {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/yaml_repair.json");
    let text = std::fs::read_to_string(path).expect("fixture file is checked in");
    serde_json::from_str(&text).expect("fixture file is valid JSON")
}

fn cases() -> Vec<Value> {
    fixtures()
        .get("cases")
        .and_then(Value::as_array)
        .expect("fixture has cases")
        .clone()
}

fn keywords(case: &Value) -> Vec<(String, Value)> {
    case["input"]["kwargs"]
        .as_object()
        .map(|map| map.iter().map(|(key, value)| (key.clone(), value.clone())).collect())
        .unwrap_or_default()
}

#[test]
fn load_yaml_matches_python() {
    for case in cases() {
        let id = case["id"].as_str().expect("case id");
        let text = case["input"]["text"].as_str().expect("case text");
        let expected = &case["load_yaml"];
        assert_eq!(expected["ok"], true, "{id}: the fixture records a failure");

        let pairs: Vec<(String, Value)> = keywords(&case);
        let borrowed: Vec<(&str, Value)> = pairs.iter().map(|(key, value)| (key.as_str(), value.clone())).collect();
        let options = LoadYamlOptions::from_keywords(&borrowed).expect("load_yaml accepts the recorded keywords");

        assert_eq!(load_yaml_with(text, &options), expected["value"], "{id}: load_yaml");
    }
}

#[test]
fn try_fix_yaml_matches_python() {
    for case in cases() {
        let id = case["id"].as_str().expect("case id");
        let text = case["input"]["text"].as_str().expect("case text");
        let expected = &case["try_fix_yaml"];

        let pairs: Vec<(String, Value)> = keywords(&case);
        let borrowed: Vec<(&str, Value)> = pairs.iter().map(|(key, value)| (key.as_str(), value.clone())).collect();

        let options = match TryFixYamlOptions::from_keywords(&borrowed) {
            Ok(options) => options,
            Err(error) => {
                // Python raises `TypeError`; the recorded class and message are both compared.
                assert_eq!(expected["ok"], false, "{id}: Python accepted the keywords");
                assert_eq!(expected["error"], "TypeError", "{id}: error class");
                assert_eq!(error.to_string(), expected["message"], "{id}: error message");
                continue;
            }
        };

        assert_eq!(expected["ok"], true, "{id}: Rust accepted keywords Python rejected");
        let expected_value = if expected["value"].is_null() {
            None
        } else {
            Some(expected["value"].clone())
        };
        assert_eq!(try_fix_yaml_with(text, &options), expected_value, "{id}: try_fix_yaml");
    }
}
