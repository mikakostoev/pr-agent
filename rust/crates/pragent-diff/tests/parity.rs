//! The recorded `diff_patch` fixtures.
//!
//! `scripts/parity/record.py --topic diff_patch` records the Python output for a handful of
//! patches. This comparator replays every case through the port, so a semantic drift shows up as
//! a diff instead of a reviewer's opinion. To add a case, ask the fixture owner for a recording;
//! never hand-edit `rust/fixtures`.

use std::path::PathBuf;

use pragent_core::{EditType, FilePatchInfo};
use pragent_diff::{count_patch_lines, decouple_and_convert_to_hunks_with_lines_numbers, handle_patch_deletions};
use pragent_diff::{split_diff_lines, to_hunk_only_patch};
use serde_json::Value;

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
        .join("diff_patch.json");
    let raw = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
    serde_json::from_str(&raw).expect("the fixture is valid JSON")
}

/// Split a multi-file diff the way the providers hand it to the parser, as the recorder does.
fn split_by_file(diff: &str) -> Vec<String> {
    let mut chunks: Vec<Vec<&str>> = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    for line in split_diff_lines(diff) {
        if line.starts_with("diff --git ") && !current.is_empty() {
            chunks.push(std::mem::take(&mut current));
        }
        current.push(line);
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks.into_iter().map(|chunk| chunk.join("\n")).collect()
}

fn file(patch: &str, head_file: &str) -> FilePatchInfo {
    let mut file = FilePatchInfo::new("a.py", patch, EditType::Modified);
    file.base_file = head_file.to_owned();
    file.head_file = head_file.to_owned();
    file
}

#[test]
fn recorded_diff_patch_cases_replay_identically() {
    let fixture = fixture();
    let cases = fixture["cases"].as_array().expect("cases is an array");
    assert!(!cases.is_empty(), "the fixture has cases");

    let mut checked = 0_usize;
    for case in cases {
        let id = case["id"].as_str().expect("every case has an id");
        let input = &case["input"];

        if let Some(diff) = input.get("diff").and_then(Value::as_str) {
            let expected = &case["split_diff_lines"]["value"];
            assert_eq!(
                Value::from(split_diff_lines(diff)),
                *expected,
                "split_diff_lines, case {id}"
            );

            let expected = &case["hunk_fingerprint"]["value"];
            let hunk_only: Vec<String> = split_by_file(diff)
                .iter()
                .map(|chunk| to_hunk_only_patch(chunk).to_owned())
                .collect();
            assert_eq!(Value::from(hunk_only), *expected, "to_hunk_only_patch, case {id}");
            checked += 1;
        }

        if let Some(patch) = input.get("patch").and_then(Value::as_str) {
            let head_file = input["head_file"].as_str().expect("the recorded patch has a head file");

            if let Some(expected) = case.get("count_patch_lines") {
                let (plus, minus) = count_patch_lines(patch);
                assert_eq!(
                    Value::from(vec![plus, minus]),
                    expected["value"],
                    "count_patch_lines, case {id}"
                );
            }

            if let Some(expected) = case.get("numbered") {
                let numbered = decouple_and_convert_to_hunks_with_lines_numbers(patch, Some(&file(patch, head_file)));
                assert_eq!(Value::from(numbered), expected["value"], "numbered hunks, case {id}");
            }

            if let Some(expected) = case.get("handle_patch_deletions") {
                let handled = handle_patch_deletions(patch, head_file, head_file, "a.py", EditType::Modified);
                assert_eq!(
                    handled.map(Value::from).unwrap_or(Value::Null),
                    expected["value"],
                    "handle_patch_deletions, case {id}"
                );
            }
            checked += 1;
        }
    }
    assert!(checked >= cases.len(), "every case exercised at least one port");
}
