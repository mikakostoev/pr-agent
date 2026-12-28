//! Settings resolution: the layer order, the merge, and the diagnostics a caller can report.
//!
//! The layers, lowest precedence first, are the ones `config_loader.py` and
//! `git_providers/utils.py` establish:
//!
//! 1. packaged defaults — `pr_agent/settings/configuration.toml`
//! 2. gitignored secrets — `settings/.secrets.toml`, then `settings_prod/.secrets.toml`, filled
//!    in only where nothing is set yet
//! 3. the repository `.pr_agent.toml`, filtered by `config_security`
//! 4. per-directory `.pr_agent.toml` files, in the order the caller supplies them (farthest
//!    directory first), filtered by the narrower per-directory allowlists
//! 5. `SECTION__KEY` environment variables, which win over every file
//! 6. request-scoped overrides handed in by the caller
//!
//! Applying settings to a provider (`apply_repo_settings`) is not this crate's job: it needs a
//! provider, so the caller resolves and then hands the snapshot to `RequestContext::settings`.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use pragent_core::{PragentError, Result};
use serde_json::{Map, Value};

use crate::coerce::parse_env_value;
use crate::merge::{insert_path, merge_section};
use crate::secrets::{fill_missing, load as load_secrets};
use crate::security::{Rejection, SettingsScope, sanitize, validate_file_security};
use crate::snapshot::SettingsSnapshot;
use crate::source::{DEFAULTS_FILE, EnvSource, FixedEnv, ProcessEnv, read_settings_file, resolve_data_dir};

/// Which layer a diagnostic came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Origin {
    label: &'static str,
    detail: Option<String>,
}

impl Origin {
    fn new(label: &'static str) -> Self {
        Self { label, detail: None }
    }

    fn with_detail(label: &'static str, detail: impl Into<String>) -> Self {
        Self {
            label,
            detail: Some(detail.into()),
        }
    }

    /// The packaged `configuration.toml` shipped with the data directory.
    #[must_use]
    pub fn packaged_defaults() -> Self {
        Self::new("packaged defaults")
    }

    /// The repository's root/global settings file.
    #[must_use]
    pub fn repository() -> Self {
        Self::new("repository settings")
    }

    /// The repository settings read from a specific file.
    #[must_use]
    pub fn repository_file(path: impl Into<String>) -> Self {
        Self::with_detail("repository settings", path)
    }

    /// A per-directory settings file, identified by the directory it was found in.
    #[must_use]
    pub fn per_directory(directory: impl Into<String>) -> Self {
        Self::with_detail("per-directory settings", directory)
    }

    /// A gitignored secrets file.
    #[must_use]
    pub fn secrets(path: impl Into<String>) -> Self {
        Self::with_detail("secrets", path)
    }

    /// The `SECTION__KEY` environment layer.
    #[must_use]
    pub fn environment() -> Self {
        Self::new("environment")
    }

    /// Request-scoped overrides handed in by the caller.
    #[must_use]
    pub fn request() -> Self {
        Self::new("request overrides")
    }

    /// The layer label, for log lines.
    #[must_use]
    pub fn label(&self) -> &'static str {
        self.label
    }
}

impl fmt::Display for Origin {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.detail {
            Some(detail) => write!(formatter, "{} ({detail})", self.label),
            None => formatter.write_str(self.label),
        }
    }
}

/// One refused setting or settings file.
///
/// A rejected key is exactly the kind of key that carries a credential, so a diagnostic holds
/// names only. Nothing here can be constructed from a value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    /// The layer that was filtered.
    pub origin: Origin,
    /// What was refused and why.
    pub rejection: Rejection,
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.origin, self.rejection)
    }
}

/// A resolved settings tree plus everything that was refused while building it.
#[derive(Debug, Clone)]
pub struct Resolution {
    settings: SettingsSnapshot,
    diagnostics: Vec<Diagnostic>,
}

impl Resolution {
    /// The request-scoped settings.
    #[must_use]
    pub fn settings(&self) -> &SettingsSnapshot {
        &self.settings
    }

    /// The settings, moved out.
    #[must_use]
    pub fn into_settings(self) -> SettingsSnapshot {
        self.settings
    }

    /// Everything that was refused, in layer order. Each entry is a warning: resolution itself
    /// succeeded, and a host-only override never reached the settings tree.
    #[must_use]
    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.diagnostics
    }

    /// Whether any layer was filtered.
    #[must_use]
    pub fn has_diagnostics(&self) -> bool {
        !self.diagnostics.is_empty()
    }

    /// Whether a specific section and key were refused, for a caller that must fail loudly.
    #[must_use]
    pub fn rejected_key(&self, section: &str, key: &str) -> bool {
        let wanted = [section.to_lowercase(), key.to_lowercase()];
        self.diagnostics.iter().any(|diagnostic| {
            let names = diagnostic.rejection.names();
            names.len() == 2 && names[0] == wanted[0] && names[1] == wanted[1]
        })
    }
}

/// A settings file the caller wants merged, either already read or to be read at resolve time.
#[derive(Debug, Clone)]
enum LayerInput {
    Text { origin: Origin, text: String },
    File { origin: Origin, path: PathBuf },
}

impl LayerInput {
    fn origin(&self) -> &Origin {
        match self {
            LayerInput::Text { origin, .. } | LayerInput::File { origin, .. } => origin,
        }
    }

    /// Read and parse, returning `None` when the layer must be skipped.
    fn document(&self, diagnostics: &mut Vec<Diagnostic>) -> Option<Value> {
        let text = match self {
            LayerInput::Text { text, .. } => text.clone(),
            LayerInput::File { path, .. } => match read_settings_file(path) {
                Ok(text) => text,
                Err(rejection) => {
                    diagnostics.push(Diagnostic {
                        origin: self.origin().clone(),
                        rejection,
                    });
                    return None;
                }
            },
        };
        let parsed = match toml::from_str::<toml::Value>(&text) {
            Ok(parsed) => parsed,
            Err(error) => {
                diagnostics.push(Diagnostic {
                    origin: self.origin().clone(),
                    rejection: Rejection::MalformedToml {
                        message: error.message().to_string(),
                    },
                });
                return None;
            }
        };
        if let Err(rejection) = validate_file_security(&parsed) {
            diagnostics.push(Diagnostic {
                origin: self.origin().clone(),
                rejection,
            });
            return None;
        }
        Some(crate::coerce::from_toml(&parsed))
    }
}

/// Builds one request's settings from the layers above.
///
/// Cheap to keep: nothing is read until [`SettingsResolver::resolve`], so a webhook handler can
/// construct a resolver per request without touching the file system.
pub struct SettingsResolver {
    data_dir: Option<PathBuf>,
    packaged_defaults: bool,
    secrets: bool,
    repository: Option<LayerInput>,
    per_directory: Vec<LayerInput>,
    env: Arc<dyn EnvSource>,
    request_overrides: Option<Value>,
}

impl Default for SettingsResolver {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for SettingsResolver {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SettingsResolver")
            .field("data_dir", &self.data_dir)
            .field("packaged_defaults", &self.packaged_defaults)
            .field("secrets", &self.secrets)
            .field("repository", &self.repository)
            .field("per_directory_layers", &self.per_directory.len())
            .field("env", &self.env)
            .field("request_overrides", &self.request_overrides.is_some())
            .finish()
    }
}

impl SettingsResolver {
    /// A resolver with packaged defaults, secrets, the process environment, and no repository
    /// layer yet.
    #[must_use]
    pub fn new() -> Self {
        Self {
            data_dir: resolve_data_dir(),
            packaged_defaults: true,
            secrets: true,
            repository: None,
            per_directory: Vec::new(),
            env: Arc::new(ProcessEnv),
            request_overrides: None,
        }
    }

    /// A resolver with no packaged defaults, secrets, environment or files: an in-memory tree.
    ///
    /// Tests use this so a resolution is a pure function of what the case supplies.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            data_dir: None,
            packaged_defaults: false,
            secrets: false,
            repository: None,
            per_directory: Vec::new(),
            env: Arc::new(FixedEnv::default()),
            request_overrides: None,
        }
    }

    /// Point the packaged defaults and the secrets lookup at a specific data directory.
    #[must_use]
    pub fn with_data_dir(mut self, data_dir: impl Into<PathBuf>) -> Self {
        self.data_dir = Some(data_dir.into());
        self
    }

    /// Skip the packaged defaults, so only the supplied layers contribute.
    #[must_use]
    pub fn without_packaged_defaults(mut self) -> Self {
        self.packaged_defaults = false;
        self
    }

    /// Skip the `.secrets.toml` lookup.
    #[must_use]
    pub fn without_secrets(mut self) -> Self {
        self.secrets = false;
        self
    }

    /// Replace the environment layer.
    #[must_use]
    pub fn with_env<E: EnvSource + 'static>(mut self, env: E) -> Self {
        self.env = Arc::new(env);
        self
    }

    /// Add the repository `.pr_agent.toml`, already read.
    #[must_use]
    pub fn with_repository_toml(mut self, origin: Origin, text: impl Into<String>) -> Self {
        self.repository = Some(LayerInput::Text {
            origin,
            text: text.into(),
        });
        self
    }

    /// Add the repository `.pr_agent.toml`, read at resolve time.
    #[must_use]
    pub fn with_repository_file(mut self, origin: Origin, path: impl Into<PathBuf>) -> Self {
        self.repository = Some(LayerInput::File {
            origin,
            path: path.into(),
        });
        self
    }

    /// Add one per-directory settings file, already read.
    ///
    /// Layers apply in the order they are added, so the caller passes the farthest directory
    /// first: a nearer file then overrides a farther one, matching `_get_per_directory_settings`.
    #[must_use]
    pub fn with_per_directory_toml(mut self, origin: Origin, text: impl Into<String>) -> Self {
        self.per_directory.push(LayerInput::Text {
            origin,
            text: text.into(),
        });
        self
    }

    /// Add one per-directory settings file, read at resolve time.
    #[must_use]
    pub fn with_per_directory_file(mut self, origin: Origin, path: impl Into<PathBuf>) -> Self {
        self.per_directory.push(LayerInput::File {
            origin,
            path: path.into(),
        });
        self
    }

    /// Trusted overrides that belong to one request, applied above the environment.
    #[must_use]
    pub fn with_request_overrides(mut self, overrides: Value) -> Self {
        self.request_overrides = Some(overrides);
        self
    }

    /// Resolve the layers into one request-scoped snapshot.
    ///
    /// # Errors
    ///
    /// Fails only when the packaged defaults are missing or unreadable: that is a broken
    /// installation, not a repository mistake. Every untrusted layer degrades to a diagnostic.
    pub fn resolve(&self) -> Result<Resolution> {
        let mut diagnostics = Vec::new();
        let mut root = Map::new();

        if self.packaged_defaults {
            self.apply_packaged_defaults(&mut root)?;
        }
        if self.secrets {
            self.apply_secrets(&mut root, &mut diagnostics);
        }
        if let Some(repository) = &self.repository {
            self.apply_untrusted(repository, SettingsScope::Repository, &mut root, &mut diagnostics);
        }
        for per_directory in &self.per_directory {
            self.apply_untrusted(per_directory, SettingsScope::PerDirectory, &mut root, &mut diagnostics);
        }
        self.apply_environment(&mut root);
        if let Some(overrides) = &self.request_overrides {
            self.apply_request_overrides(overrides, &mut root, &mut diagnostics);
        }

        for diagnostic in &diagnostics {
            tracing::warn!(target: "pragent_config", "{diagnostic}");
        }
        Ok(Resolution {
            settings: SettingsSnapshot::new(Value::Object(root)),
            diagnostics,
        })
    }

    fn apply_packaged_defaults(&self, root: &mut Map<String, Value>) -> Result<()> {
        let data_dir = self.data_dir.clone().ok_or_else(|| {
            PragentError::Config(format!(
                "no settings data directory: set PR_AGENT_DATA_DIR to the directory holding {DEFAULTS_FILE}"
            ))
        })?;
        let path = data_dir.join(DEFAULTS_FILE);
        let text = read_settings_file(&path)
            .map_err(|rejection| PragentError::Config(format!("packaged defaults unavailable: {rejection}")))?;
        let document = toml::from_str::<toml::Value>(&text).map_err(|error| {
            PragentError::Config(format!(
                "packaged defaults are not valid TOML ({}): {}",
                path.display(),
                error.message()
            ))
        })?;
        let Value::Object(defaults) = crate::coerce::from_toml(&document) else {
            return Err(PragentError::Config(
                "packaged defaults are not a TOML table".to_string(),
            ));
        };
        for (section, contents) in defaults {
            let Value::Object(contents) = contents else {
                root.insert(section, contents);
                continue;
            };
            merge_section(root, &section, &contents);
        }
        Ok(())
    }

    fn apply_secrets(&self, root: &mut Map<String, Value>, diagnostics: &mut Vec<Diagnostic>) {
        let Some(data_dir) = &self.data_dir else {
            return;
        };
        let secrets = load_secrets(data_dir);
        for rejection in secrets.rejections {
            diagnostics.push(Diagnostic {
                origin: Origin::secrets(data_dir.display().to_string()),
                rejection,
            });
        }
        for (section, contents) in secrets.sections {
            for (key, value) in contents {
                fill_missing(root, &section, &key, &value);
            }
        }
    }

    fn apply_untrusted(
        &self,
        layer: &LayerInput,
        scope: SettingsScope,
        root: &mut Map<String, Value>,
        diagnostics: &mut Vec<Diagnostic>,
    ) {
        let Some(document) = layer.document(diagnostics) else {
            return;
        };
        let sanitized = sanitize(&document, scope);
        for rejection in sanitized.rejections {
            diagnostics.push(Diagnostic {
                origin: layer.origin().clone(),
                rejection,
            });
        }
        for section in sanitized.sections {
            merge_section(root, &section.name, &section.keys);
        }
    }

    fn apply_environment(&self, root: &mut Map<String, Value>) {
        for (name, raw) in self.env.vars() {
            // Dynaconf splits a nested environment name on `__`; a name without it is a
            // top-level setting, which is what `envvar_prefix=False` produces in Python.
            let segments: Vec<String> = name.split("__").map(str::to_string).collect();
            insert_path(root, &segments, parse_env_value(&raw));
        }
    }

    fn apply_request_overrides(
        &self,
        overrides: &Value,
        root: &mut Map<String, Value>,
        diagnostics: &mut Vec<Diagnostic>,
    ) {
        let Value::Object(overrides) = overrides else {
            diagnostics.push(Diagnostic {
                origin: Origin::request(),
                rejection: Rejection::MalformedToml {
                    message: "request overrides are not a table".to_string(),
                },
            });
            return;
        };
        for (section, contents) in overrides {
            match contents {
                Value::Object(contents) => merge_section(root, section, contents),
                other => {
                    root.insert(section.clone(), other.clone());
                }
            }
        }
    }
}

/// Resolve settings with the default layer stack: packaged defaults, secrets, and the
/// environment. A binary calls this when it has no repository context.
///
/// # Errors
///
/// As [`SettingsResolver::resolve`].
pub fn resolve_default() -> Result<Resolution> {
    SettingsResolver::new().resolve()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_renders_its_detail() {
        assert_eq!(Origin::repository().to_string(), "repository settings");
        assert_eq!(
            Origin::per_directory("services/api").to_string(),
            "per-directory settings (services/api)"
        );
        assert_eq!(Origin::environment().label(), "environment");
    }

    #[test]
    fn a_missing_data_directory_is_a_hard_error() {
        let resolver = SettingsResolver::new().with_data_dir("/nonexistent/pr_agent/settings");
        let error = resolver.resolve().expect_err("packaged defaults are required");
        assert!(matches!(error, PragentError::Config(_)));
    }

    #[test]
    fn an_empty_resolver_resolves_to_an_empty_tree() {
        let resolution = SettingsResolver::empty().resolve().expect("nothing to read");
        assert_eq!(resolution.settings().as_value(), &Value::Object(Map::new()));
        assert!(!resolution.has_diagnostics());
    }
}
