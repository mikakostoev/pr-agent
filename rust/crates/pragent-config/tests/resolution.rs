//! Table-driven resolution parity against expectations recorded from the Python loader.
//!
//! `data/resolution_cases.json` is produced by running Dynaconf 3.3.5 and the real
//! `pr_agent/config_security.py` filters over the real
//! `pr_agent/settings/configuration.toml`, so each case asserts what the Python implementation
//! actually returns for the same layers — not what this crate believes it should return. The
//! recording empties the environment per case (Dynaconf's `envvar_prefix=False` reads every
//! variable) and reads values while that environment is still in place, because Dynaconf defers
//! loader execution to the first access.
//!
//! `__missing__` means Dynaconf returned its sentinel for a path it does not know.

#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;

use pragent_config::{Origin, SettingsResolver};
use pragent_core::ports::SettingsView;
use serde_json::Value;

/// The placeholder the recording uses for a path that is absent.
const MISSING: &str = "__missing__";

fn recorded() -> Value {
    serde_json::from_str(include_str!("data/resolution_cases.json")).expect("the recording is valid JSON")
}

fn environment(case: &Value) -> BTreeMap<String, String> {
    case.get("env")
        .and_then(Value::as_object)
        .map(|variables| {
            variables
                .iter()
                .map(|(name, value)| (name.clone(), value.as_str().unwrap().to_string()))
                .collect()
        })
        .unwrap_or_default()
}

fn resolver_for(case: &Value) -> SettingsResolver {
    // Recorded cases always start from the packaged defaults and never read `.secrets.toml`, so
    // a developer's gitignored file cannot change an expectation.
    let mut resolver = SettingsResolver::new().without_secrets().with_env(environment(case));
    if let Some(text) = case.get("repository").and_then(Value::as_str) {
        resolver = resolver.with_repository_toml(Origin::repository(), text);
    }
    for (index, text) in case
        .get("per_directory")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .enumerate()
    {
        resolver = resolver.with_per_directory_toml(
            Origin::per_directory(format!("services/service-{index}")),
            text.as_str().unwrap(),
        );
    }
    if let Some(overrides) = case.get("request").filter(|value| !value.is_null()) {
        resolver = resolver.with_request_overrides(overrides.clone());
    }
    resolver
}

#[test]
fn recorded_python_expectations_hold() {
    let document = recorded();
    assert!(
        document["recorded_with"].as_str().is_some_and(|text| !text.is_empty()),
        "the recording names the implementation it came from"
    );
    let cases = document["cases"].as_array().expect("cases are a list");
    assert!(
        cases.len() >= 25,
        "the table covers at least 25 recorded cases, found {}",
        cases.len()
    );
    let mut assertions = 0;
    for case in cases {
        let id = case["id"].as_str().expect("every case is named");
        let resolution = resolver_for(case)
            .resolve()
            .unwrap_or_else(|error| panic!("{id}: resolution failed: {error}"));
        let expectations = case["expect"].as_object().expect("expectations are a table");
        assert!(!expectations.is_empty(), "{id}: a case asserts at least one path");
        for (path, expected) in expectations {
            let actual = resolution.settings().get(path);
            if expected.as_str() == Some(MISSING) {
                assert!(actual.is_none(), "{id}: {path} must stay absent, found {actual:?}");
            } else {
                assert_eq!(actual, Some(expected), "{id}: {path}");
            }
            assertions += 1;
        }
    }
    assert!(assertions >= 40, "the table asserts at least 40 values");
}

#[test]
fn a_host_only_override_is_reported_and_kept_out() {
    let resolution = SettingsResolver::new()
        .without_secrets()
        .with_env(BTreeMap::new())
        .with_repository_toml(
            Origin::repository(),
            "[config]\nbot_display_name = \"Impostor\"\nmodel = \"repo-model\"\n",
        )
        .resolve()
        .expect("resolution succeeds");

    // The allowed key is applied...
    assert_eq!(
        resolution.settings().get_str("config.model").as_deref(),
        Some("repo-model")
    );
    // ...the host-only key is refused, and the refusal names the key without its value.
    assert!(resolution.rejected_key("config", "bot_display_name"));
    assert!(
        resolution
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.to_string().contains("bot_display_name"))
    );
    assert!(
        !resolution
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.to_string().contains("Impostor"))
    );
    assert_eq!(
        resolution.settings().get_str("config.bot_display_name").as_deref(),
        Some("PR-Agent")
    );
}

#[test]
fn a_missing_repository_file_is_a_diagnostic() {
    let resolution = SettingsResolver::new()
        .without_secrets()
        .with_env(BTreeMap::new())
        .with_repository_file(Origin::repository(), "/nonexistent/.pr_agent.toml")
        .resolve()
        .expect("a missing file never fails a resolution");
    assert_eq!(resolution.diagnostics().len(), 1);
    assert_eq!(
        resolution.settings().get_str("config.model").as_deref(),
        Some("gpt-6.1-sol")
    );
}

#[test]
fn a_malformed_repository_file_keeps_the_defaults() {
    let resolution = SettingsResolver::new()
        .without_secrets()
        .with_env(BTreeMap::new())
        .with_repository_toml(Origin::repository(), "[config]\nmodel = \"unterminated\n")
        .resolve()
        .expect("a malformed file never fails a resolution");
    assert_eq!(resolution.diagnostics().len(), 1);
    assert!(matches!(
        resolution.diagnostics()[0].rejection,
        pragent_config::Rejection::MalformedToml { .. }
    ));
    assert_eq!(
        resolution.settings().get_str("config.model").as_deref(),
        Some("gpt-6.1-sol")
    );
}

#[tokio::test]
async fn two_requests_resolve_independent_snapshots() {
    let first = SettingsResolver::new()
        .without_secrets()
        .with_env(BTreeMap::new())
        .with_repository_toml(Origin::repository(), "[config]\nmodel = \"first\"\n")
        .resolve()
        .expect("resolution succeeds");
    let second = SettingsResolver::new()
        .without_secrets()
        .with_env(BTreeMap::new())
        .with_repository_toml(Origin::repository(), "[config]\nmodel = \"second\"\n")
        .resolve()
        .expect("resolution succeeds");

    assert_eq!(first.settings().get_str("config.model").as_deref(), Some("first"));
    assert_eq!(second.settings().get_str("config.model").as_deref(), Some("second"));
    assert_ne!(first.settings(), second.settings());

    // Handing both to two request contexts is an `Arc` bump each, never a deep copy.
    let (left, right) = tokio::join!(
        pragent_core::context::with_request_context(
            pragent_core::context::RequestContext::new("a").with_settings(first.settings().shared()),
            async { pragent_core::context::current().expect("in scope").settings }
        ),
        pragent_core::context::with_request_context(
            pragent_core::context::RequestContext::new("b").with_settings(second.settings().shared()),
            async { pragent_core::context::current().expect("in scope").settings }
        ),
    );
    assert_eq!(left.expect("settings")["config"]["model"], "first");
    assert_eq!(right.expect("settings")["config"]["model"], "second");
}
