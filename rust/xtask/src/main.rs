//! Developer tasks for the Rust port.
//!
//! `cargo xtask <command>` keeps multi-step developer workflows out of the test suite.
//!
//! The parity harness is the important one: the Rust port is compared against fixtures recorded
//! from the Python implementation (`scripts/parity/record.py`), so a porting bug shows up as a
//! diff instead of a reviewer's opinion. `parity` here validates the fixture corpus; each crate
//! registers its own comparator test against the topic it owns.

#![cfg_attr(test, allow(clippy::unwrap_used))]
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "\
usage: cargo xtask <command>

commands:
  parity [--topic <name>]   validate the recorded Python fixtures under rust/fixtures
  record [--topic <name>]   print how to re-record fixtures from the Python implementation
  help                      print this message

A crate that ports a topic adds a test that reads the same fixture file and compares its own
output against the recorded `value`. The fixture files themselves are validated here so a
hand-edited or stale corpus fails before a comparator misreads it.
";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("xtask: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let topic = topic_arg(&args);
    match args.first().map(String::as_str).unwrap_or("help") {
        "parity" => parity(topic.as_deref()),
        "record" => {
            let selector = topic.map(|topic| format!(" --topic {topic}")).unwrap_or_default();
            println!("record: PYTHONPATH=. .venv/bin/python scripts/parity/record.py{selector}");
            Ok(())
        }
        "help" | "--help" | "-h" => {
            println!("{USAGE}");
            Ok(())
        }
        other => Err(format!("unknown command: {other}\n\n{USAGE}")),
    }
}

fn topic_arg(args: &[String]) -> Option<String> {
    let index = args.iter().position(|arg| arg == "--topic")?;
    args.get(index + 1).cloned()
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("fixtures")
}

/// Validate every fixture file, or only `topic` when one is named.
fn parity(topic: Option<&str>) -> Result<(), String> {
    let directory = fixture_dir();
    let entries =
        std::fs::read_dir(&directory).map_err(|error| format!("cannot read {}: {error}", directory.display()))?;

    let mut files: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "json"))
        .collect();
    files.sort();

    if files.is_empty() {
        return Err(format!("no fixtures in {}", directory.display()));
    }

    let mut total_cases = 0_usize;
    let mut seen_topics = BTreeSet::new();
    for file in files {
        let stem = file
            .file_stem()
            .and_then(|stem| stem.to_str())
            .ok_or_else(|| format!("fixture without a name: {}", file.display()))?;
        if topic.is_some_and(|wanted| wanted != stem) {
            continue;
        }

        let raw = std::fs::read_to_string(&file).map_err(|error| format!("cannot read {stem}: {error}"))?;
        let fixture: serde_json::Value =
            serde_json::from_str(&raw).map_err(|error| format!("{stem}: invalid JSON: {error}"))?;

        let declared_topic = fixture
            .get("topic")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| format!("{stem}: missing string field `topic`"))?;
        if declared_topic != stem {
            return Err(format!("{stem}: declares topic `{declared_topic}`"));
        }

        let generator = fixture
            .get("generator")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| format!("{stem}: missing string field `generator`"))?;
        if generator != "scripts/parity/record.py" {
            return Err(format!("{stem}: unexpected generator `{generator}`"));
        }

        let cases = fixture
            .get("cases")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| format!("{stem}: missing array field `cases`"))?;
        if cases.is_empty() {
            return Err(format!("{stem}: no cases"));
        }

        let mut ids = BTreeSet::new();
        for (index, case) in cases.iter().enumerate() {
            let id = case
                .get("id")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| format!("{stem}: case {index} has no string `id`"))?;
            if !ids.insert(id.to_owned()) {
                return Err(format!("{stem}: duplicate case id `{id}`"));
            }
            if case.get("input").is_none() {
                return Err(format!("{stem}: case `{id}` has no `input`"));
            }
        }

        println!("{stem}: {} cases", cases.len());
        total_cases += cases.len();
        seen_topics.insert(declared_topic.to_owned());
    }

    if seen_topics.is_empty() {
        return Err(format!("no fixture matched topic {}", topic.unwrap_or("<all>")));
    }

    println!(
        "parity: {} topics, {total_cases} cases validated (comparators live in the owning crate's tests)",
        seen_topics.len()
    );
    Ok(())
}
