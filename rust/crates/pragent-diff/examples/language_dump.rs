//! Temporary driver used to compare the language helpers with the Python reference.

use pragent_core::ports::SettingsView;
use pragent_core::{EditType, FilePatchInfo};
use pragent_diff::{
    BadExtensions, LanguageExtensions, filter_files_by_extensions,
    partition_files_by_language_filter, sort_files_by_main_languages,
};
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
    let raw = std::fs::read_to_string("/tmp/ref/language_cases.json").expect("cases");
    let data: Value = serde_json::from_str(&raw).expect("json");
    let names: Vec<&str> = data["names"].as_array().expect("names").iter().map(|n| n.as_str().unwrap_or_default()).collect();
    let files: Vec<FilePatchInfo> = names
        .iter()
        .map(|name| FilePatchInfo::new(*name, "", EditType::Modified))
        .collect();
    let settings = JsonSettings { value: data["settings"].clone() };
    let bad = BadExtensions::from_settings(&settings);
    let extensions = LanguageExtensions::from_settings(&settings);

    let mut out = Map::new();
    let (valid, filtered) = partition_files_by_language_filter(&files, &bad);
    out.insert(
        "bad_extensions".to_owned(),
        json!(valid.iter().map(|f| f.filename.clone()).collect::<Vec<_>>()),
    );
    out.insert(
        "partition".to_owned(),
        json!([valid.iter().map(|f| f.filename.clone()).collect::<Vec<_>>(), filtered]),
    );
    out.insert(
        "by_extensions".to_owned(),
        json!(filter_files_by_extensions(&files, &["MD".to_owned(), "js".to_owned()])
            .iter()
            .map(|f| f.filename.clone())
            .collect::<Vec<_>>()),
    );
    let mut valid_map = Map::new();
    for file in &files {
        valid_map.insert(file.filename.clone(), Value::Bool(pragent_diff::is_valid_file(&file.filename, &bad)));
    }
    out.insert("is_valid".to_owned(), Value::Object(valid_map));

    let mut sorted = Vec::new();
    for languages in data["languages"].as_array().expect("languages") {
        // `numeric_languages` drops a string size, exactly as the Python helper does.
        let raw_pairs: Vec<(String, Value)> = languages
            .as_object()
            .expect("map")
            .iter()
            .map(|(name, size)| (name.clone(), size.clone()))
            .collect();
        let pairs = pragent_diff::numeric_languages(&raw_pairs);
        let groups = sort_files_by_main_languages(&pairs, &files, &extensions, &bad);
        sorted.push(json!(groups
            .iter()
            .map(|group| json!({
                "language": group.language,
                "files": group.files.iter().map(|f| f.filename.clone()).collect::<Vec<_>>(),
            }))
            .collect::<Vec<_>>()));
    }
    out.insert("sorted".to_owned(), Value::Array(sorted));
    println!("{}", serde_json::to_string_pretty(&Value::Object(out)).expect("json"));
}
