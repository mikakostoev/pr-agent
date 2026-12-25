//! Temporary driver used to compare `parse_unified_diff` with the Python reference.

use pragent_core::EditType;
use pragent_diff::parse_unified_diff;
use serde_json::{Map, Value, json};

fn edit_type(edit: EditType) -> &'static str {
    match edit {
        EditType::Added => "ADDED",
        EditType::Deleted => "DELETED",
        EditType::Modified => "MODIFIED",
        EditType::Renamed => "RENAMED",
        EditType::Unknown => "UNKNOWN",
    }
}

fn main() {
    let raw = std::fs::read_to_string("/tmp/ref/diff_cases.json").expect("cases");
    let cases: Map<String, Value> = serde_json::from_str(&raw).expect("json");
    let mut out = Map::new();
    for (name, diff) in cases {
        let diff = diff.as_str().expect("diff");
        match parse_unified_diff(diff) {
            Ok(files) => {
                let entries: Vec<Value> = files
                    .iter()
                    .map(|file| {
                        json!({
                            "filename": file.filename,
                            "old": file.old_filename,
                            "edit_type": edit_type(file.edit_type),
                            "patch": file.patch,
                            "plus": file.num_plus_lines,
                            "minus": file.num_minus_lines,
                        })
                    })
                    .collect();
                out.insert(name, Value::Array(entries));
            }
            Err(_) => {
                out.insert(name, json!({"error": "UnidiffParseError"}));
            }
        }
    }
    println!("{}", serde_json::to_string_pretty(&Value::Object(out)).expect("json"));
}
