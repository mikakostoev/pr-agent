//! Temporary driver used to compare the unchanged-diff records with the Python reference.

use std::collections::BTreeMap;

use pragent_core::{EditType, FilePatchInfo};
use pragent_diff::{
    RunState, diff_fingerprint, format_unchanged_diff_marker, parse_unchanged_diff_comment,
    render_unchanged_diff_comment,
};
use serde_json::{Map, Value, json};

fn state(value: &Value) -> RunState {
    RunState {
        diff_hash: value["diff_hash"].as_str().unwrap_or_default().to_owned(),
        head_sha: value["head_sha"].as_str().unwrap_or_default().to_owned(),
        target_branch: value["target_branch"].as_str().unwrap_or_default().to_owned(),
    }
}

fn main() {
    let states: Vec<RunState> = vec![
        RunState {
            diff_hash: "a".repeat(64),
            head_sha: "1234567".to_owned(),
            target_branch: "main".to_owned(),
        },
        RunState {
            diff_hash: "b".repeat(64),
            head_sha: String::new(),
            target_branch: "feature/x".to_owned(),
        },
        RunState {
            diff_hash: "c".repeat(64),
            head_sha: "abcdef0123456789".to_owned(),
            target_branch: "a-->b".to_owned(),
        },
        RunState {
            diff_hash: "d".repeat(64),
            head_sha: "1234567".to_owned(),
            target_branch: "é ü".to_owned(),
        },
    ];
    let tools = ["review", "describe", "improve", "ask"];
    let mut out = Map::new();
    out.insert(
        "markers".to_owned(),
        json!(tools
            .iter()
            .zip(states.iter())
            .map(|(tool, state)| format_unchanged_diff_marker(tool, state))
            .collect::<Vec<_>>()),
    );

    let mut records = BTreeMap::new();
    records.insert("review".to_owned(), states[0].clone());
    records.insert("describe".to_owned(), states[1].clone());
    let mut skipped = BTreeMap::new();
    skipped.insert("review".to_owned(), "commit".to_owned());
    skipped.insert("improve".to_owned(), "diff".to_owned());
    let render = render_unchanged_diff_comment(&records, &skipped);
    out.insert("render".to_owned(), Value::String(render.clone()));

    let (parsed_records, parsed_skipped) = parse_unchanged_diff_comment(&render);
    let mut roundtrip = Map::new();
    for (tool, state) in &parsed_records {
        roundtrip.insert(
            tool.clone(),
            json!({
                "diff_hash": state.diff_hash,
                "head_sha": state.head_sha,
                "target_branch": state.target_branch,
            }),
        );
    }
    out.insert("parse_render_roundtrip".to_owned(), Value::Object(roundtrip));
    out.insert("parse_skipped".to_owned(), json!(parsed_skipped));

    let no_identity = format_unchanged_diff_marker("review", &states[0]);
    let (records, skipped) = parse_unchanged_diff_comment(&no_identity);
    out.insert(
        "parse_no_identity".to_owned(),
        json!([records.len(), skipped.len()]),
    );
    let short = format!(
        "<!-- pr-agent:unchanged-diff -->\n<!-- pr-agent:unchanged-diff:review deadbeef 1234567 main -->"
    );
    let (records, _) = parse_unchanged_diff_comment(&short);
    out.insert("parse_short_hash".to_owned(), json!([records.len(), 0]));

    let mut first = FilePatchInfo::new("a.py", "@@ -1,2 +1,2 @@\n-a\n+b\n", EditType::Modified);
    first.head_file = String::new();
    let mut second = FilePatchInfo::new("new.py", "@@ -5 +5 @@\n-x\n+y\n", EditType::Modified);
    second.old_filename = Some("old.py".to_owned());
    let mut third = FilePatchInfo::new("b.py", "", EditType::Modified);
    third.patch = String::new();
    out.insert("fingerprint".to_owned(), Value::String(diff_fingerprint(&[first, second, third])));

    let _ = state;
    println!("{}", serde_json::to_string_pretty(&Value::Object(out)).expect("json"));
}
