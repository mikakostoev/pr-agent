//! Temporary driver used to compare `extend_patch` with the Python reference.

use pragent_diff::{ExtendOptions, extend_patch};
use serde_json::{Map, Value};

fn main() {
    let raw = std::fs::read_to_string("/tmp/ref/extend_cases.json").expect("cases");
    let cases: Vec<Value> = serde_json::from_str(&raw).expect("json");
    let mut out = Map::new();
    for case in cases {
        let id = case["id"].as_str().expect("id").to_owned();
        let skip: Vec<String> = case
            .get("skip")
            .and_then(Value::as_array)
            .map(|items| items.iter().filter_map(Value::as_str).map(str::to_owned).collect())
            .unwrap_or_default();
        let filename = match skip.first() {
            Some(extension) => format!("a{extension}"),
            None => "a.py".to_owned(),
        };
        let options = ExtendOptions {
            extra_lines_before: 0,
            extra_lines_after: 0,
            allow_dynamic_context: case
                .get("allow_dynamic_context")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            max_extra_lines_before_dynamic_context: case
                .get("max_dynamic")
                .and_then(Value::as_i64)
                .unwrap_or(10),
            skip_extension_types: skip,
        };
        let result = extend_patch(
            case["original"].as_str().unwrap_or_default(),
            case["patch"].as_str().unwrap_or_default(),
            case["before"].as_i64().unwrap_or(0),
            case["after"].as_i64().unwrap_or(0),
            &filename,
            case["new"].as_str().unwrap_or_default(),
            &options,
        );
        out.insert(id, Value::String(result));
    }
    println!("{}", serde_json::to_string_pretty(&Value::Object(out)).expect("json"));
}
