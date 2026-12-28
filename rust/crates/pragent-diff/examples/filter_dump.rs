//! Temporary driver used to compare the ignore filter with the Python reference.

use pragent_core::EditType;
use pragent_core::ports::SettingsView;
use pragent_core::FilePatchInfo;
use pragent_diff::{FilterPlatform, filter_ignored_with_status};
use serde_json::{Map, Value, json};

#[derive(Debug, Clone)]
struct JsonSettings {
    value: Value,
}

impl SettingsView for JsonSettings {
    fn raw(&self, dotted_path: &str) -> Option<&Value> {
        let mut current = &self.value;
        for segment in dotted_path.split('.') {
            let entries = current.as_object()?;
            current = entries.get(segment)?;
        }
        Some(current)
    }
}

fn main() {
    let raw = std::fs::read_to_string("/tmp/ref/filter_cases.json").expect("cases");
    let data: Value = serde_json::from_str(&raw).expect("json");
    let files: Vec<FilePatchInfo> = data["files"]
        .as_array()
        .expect("files")
        .iter()
        .map(|name| FilePatchInfo::new(name.as_str().unwrap_or_default(), "", EditType::Modified))
        .collect();
    let cases = data["cases"].as_object().expect("cases");
    let mut out = Map::new();
    for (name, case) in cases {
        let settings = JsonSettings {
            value: json!({
                "config": {"ignore_language_framework": case["generators"]},
                "ignore": {"regex": case["regex"], "glob": case["glob"]},
                "generated_code": {"proto": case["generated"]},
            }),
        };
        let platform = match case["platform"].as_str().unwrap_or("github") {
            "github" => FilterPlatform::Github,
            "azure" => FilterPlatform::Azure,
            other => FilterPlatform::Other(other.to_owned()),
        };
        let case_files: Vec<FilePatchInfo> = case["files"]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .map(|name| FilePatchInfo::new(name.as_str().unwrap_or_default(), "", EditType::Modified))
                    .collect()
            })
            .unwrap_or_else(|| files.clone());
        let filtered = filter_ignored_with_status(&case_files, &platform, &settings);
        out.insert(
            name.clone(),
            json!({
                "files": filtered.files.iter().map(|file| file.filename.clone()).collect::<Vec<_>>(),
                "complete": filtered.complete,
            }),
        );
    }
    println!("{}", serde_json::to_string_pretty(&Value::Object(out)).expect("json"));
}
