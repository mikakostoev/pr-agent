//! Parity against the token-count cases recorded from the Python implementation.
//!
//! `rust/fixtures/tokens.json` is produced by `scripts/parity/record.py` from
//! `pr_agent.algo.token_handler.TokenEncoder`, so a difference here is a wrong encoder, a wrong
//! model-to-encoding mapping, or a wrong fallback.

use pragent_prompt::tokens::count_tokens;
use serde_json::Value;

fn cases() -> Vec<Value> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/tokens.json");
    let text = std::fs::read_to_string(path).expect("fixture file is checked in");
    let fixture: Value = serde_json::from_str(&text).expect("fixture file is valid JSON");
    fixture
        .get("cases")
        .and_then(Value::as_array)
        .expect("fixture has cases")
        .clone()
}

#[test]
fn token_counts_match_python() {
    let cases = cases();
    assert!(!cases.is_empty(), "the fixture carries at least one case");
    for case in cases {
        let id = case["id"].as_str().expect("case id");
        let model = case["input"]["model"].as_str().expect("case model");
        let text = case["input"]["text"].as_str().expect("case text");
        let expected = case["count"]["ok"].as_bool().expect("case records a token count");
        assert!(expected, "{id}: the fixture records a failure");
        let expected = case["count"]["value"].as_u64().expect("case value");
        assert_eq!(count_tokens(model, text) as u64, expected, "{id}: count for {model}");
    }
}
