//! Secrets loading: environment first, then the gitignored `.secrets.toml` files.
//!
//! The precedence asserted here is `apply_secrets_to_config`'s: a value the host already supplied
//! is never replaced by a file on disk, a missing file is a warning, and a malformed or forbidden
//! file is skipped instead of failing the command.

#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use pragent_config::{Origin, Rejection, SettingsResolver, resolve_data_dir};
use pragent_core::ports::SettingsView;

static NEXT_DIRECTORY: AtomicU64 = AtomicU64::new(0);

/// A throwaway data directory, removed when the test finishes.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let suffix = NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("pragent-config-{}-{label}-{suffix}", std::process::id()));
        std::fs::create_dir_all(&path).expect("the temp directory is writable");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write(&self, name: &str, contents: &str) -> PathBuf {
        let path = self.path.join(name);
        std::fs::write(&path, contents).expect("the temp file is writable");
        path
    }

    /// Copy the packaged defaults in, so the temp directory is a complete data directory.
    fn with_packaged_defaults(self) -> Self {
        let source = resolve_data_dir()
            .expect("the checkout provides pr_agent/settings")
            .join("configuration.toml");
        std::fs::copy(source, self.path.join("configuration.toml")).expect("the defaults are readable");
        self
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn resolver(data_dir: &Path, env: &[(&str, &str)]) -> SettingsResolver {
    let environment: BTreeMap<String, String> = env
        .iter()
        .map(|(name, value)| ((*name).to_string(), (*value).to_string()))
        .collect();
    SettingsResolver::new().with_data_dir(data_dir).with_env(environment)
}

#[test]
fn the_environment_beats_the_secrets_file() {
    let directory = TempDir::new("env-first").with_packaged_defaults();
    directory.write(
        ".secrets.toml",
        "[openai]\nkey = \"from-file\"\nmodel = \"from-file\"\n",
    );

    let resolution = resolver(directory.path(), &[("OPENAI__KEY", "from-env")])
        .resolve()
        .expect("resolution succeeds");

    assert_eq!(resolution.settings().get_str("openai.key").as_deref(), Some("from-env"));
    // A key the environment does not mention is filled in from the file.
    assert_eq!(
        resolution.settings().get_str("openai.model").as_deref(),
        Some("from-file")
    );
}

#[test]
fn an_empty_environment_value_still_wins() {
    // Python loads `.secrets.toml` before `env_loader`, so an explicitly empty environment value
    // ends up empty in the final settings, and this resolution matches that order.
    let directory = TempDir::new("empty-env").with_packaged_defaults();
    directory.write(".secrets.toml", "[openai]\nmodel = \"from-file\"\n");
    let resolution = resolver(directory.path(), &[("OPENAI__MODEL", "")])
        .resolve()
        .expect("resolution succeeds");
    assert_eq!(resolution.settings().get_str("openai.model").as_deref(), Some(""));
}

#[test]
fn a_secret_never_replaces_an_existing_default() {
    let directory = TempDir::new("existing").with_packaged_defaults();
    directory.write(".secrets.toml", "[config]\nmodel = \"from-file\"\n");
    let resolution = resolver(directory.path(), &[]).resolve().expect("resolution succeeds");
    assert_eq!(
        resolution.settings().get_str("config.model").as_deref(),
        Some("gpt-6.1-sol")
    );
}

#[test]
fn a_missing_secrets_file_is_only_a_warning() {
    let directory = TempDir::new("missing").with_packaged_defaults();
    let resolution = resolver(directory.path(), &[])
        .resolve()
        .expect("a missing secrets file never fails a resolution");
    let missing: Vec<&Rejection> = resolution
        .diagnostics()
        .iter()
        .filter(|diagnostic| matches!(diagnostic.rejection, Rejection::MissingFile { .. }))
        .map(|diagnostic| &diagnostic.rejection)
        .collect();
    assert_eq!(missing.len(), 2, "both secrets paths are reported");
    assert_eq!(
        resolution.settings().get_str("config.model").as_deref(),
        Some("gpt-6.1-sol")
    );
}

#[test]
fn a_malformed_secrets_file_is_skipped_without_leaking_its_contents() {
    let directory = TempDir::new("malformed").with_packaged_defaults();
    directory.write(".secrets.toml", "[openai]\nkey = \"unterminated\n");
    let resolution = resolver(directory.path(), &[])
        .resolve()
        .expect("a malformed secrets file never fails a resolution");
    assert!(
        resolution
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.origin.to_string().starts_with("secrets"))
    );
    assert!(
        !resolution
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.to_string().contains("unterminated"))
    );
    assert!(resolution.settings().get("openai.key").is_none());
}

#[test]
fn a_forbidden_directive_skips_the_whole_file() {
    let directory = TempDir::new("forbidden").with_packaged_defaults();
    directory.write(
        ".secrets.toml",
        "[openai]\nkey = \"sk-secret\"\n[openai.includes]\npath = \"other.toml\"\n",
    );
    let resolution = resolver(directory.path(), &[])
        .resolve()
        .expect("a forbidden directive never fails a resolution");
    assert!(
        resolution
            .diagnostics()
            .iter()
            .any(|diagnostic| matches!(diagnostic.rejection, Rejection::ForbiddenDirective { .. }))
    );
    assert!(resolution.settings().get("openai.key").is_none());
    assert!(
        !resolution
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.to_string().contains("sk-secret"))
    );
}

#[test]
fn the_production_secrets_file_wins_over_the_local_one() {
    // The layout mirrors the package: `pr_agent/settings/` and its sibling `pr_agent/settings_prod/`.
    let directory = TempDir::new("ordered");
    let settings = directory.path().join("settings");
    let production = directory.path().join("settings_prod");
    std::fs::create_dir_all(&settings).expect("the settings directory is writable");
    std::fs::create_dir_all(&production).expect("the production directory is writable");
    std::fs::write(
        settings.join(".secrets.toml"),
        "[openai]\nkey = \"from-local\"\nmodel = \"local\"\n",
    )
    .expect("the local secrets file is writable");
    std::fs::write(production.join(".secrets.toml"), "[openai]\nkey = \"from-prod\"\n")
        .expect("the production secrets file is writable");

    let resolution = SettingsResolver::new()
        .with_data_dir(&settings)
        .without_packaged_defaults()
        .with_env(BTreeMap::<String, String>::new())
        .resolve()
        .expect("resolution succeeds");
    // The later file wins for a repeated key; a key only the earlier file sets survives.
    assert_eq!(
        resolution.settings().get_str("openai.key").as_deref(),
        Some("from-prod")
    );
    assert_eq!(resolution.settings().get_str("openai.model").as_deref(), Some("local"));
}

#[test]
fn the_request_layer_is_reported_as_such() {
    let resolution = SettingsResolver::new()
        .without_packaged_defaults()
        .without_secrets()
        .with_env(BTreeMap::<String, String>::new())
        .with_request_overrides(serde_json::json!("not a table"))
        .resolve()
        .expect("resolution succeeds");
    assert_eq!(resolution.diagnostics().len(), 1);
    assert_eq!(
        resolution.diagnostics()[0].origin.to_string(),
        Origin::request().to_string()
    );
}
