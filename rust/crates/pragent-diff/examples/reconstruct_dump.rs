//! Temporary driver used to compare `reconstruct_base_file_checked` with the Python reference.

use pragent_diff::reconstruct_base_file_checked;
use serde_json::{Map, Value};

fn main() {
    let raw = std::fs::read_to_string("/tmp/ref/reconstruct_cases.json").expect("cases");
    let cases: Map<String, Value> = serde_json::from_str(&raw).expect("json");
    let mut out = Map::new();
    for (name, case) in cases {
        let head = case["head"].as_str().unwrap_or_default();
        let patch = case["patch"].as_str().unwrap_or_default();
        let value = match reconstruct_base_file_checked(head, patch) {
            Some(base) => Value::String(base),
            None => Value::Null,
        };
        out.insert(name, value);
    }
    println!("{}", serde_json::to_string_pretty(&Value::Object(out)).expect("json"));
}
