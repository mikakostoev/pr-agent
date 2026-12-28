//! Where settings come from: the shared data directory, files, and the environment.
//!
//! This module is the only place in the workspace that touches `std::env`. Everything above it
//! takes an [`EnvSource`], so a test resolves settings from an in-memory map and never inherits
//! the developer's environment.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::security::{MAX_TOML_SIZE_IN_BYTES, Rejection};

/// Environment variable that points at `pr_agent/settings` in a deployment.
pub const DATA_DIR_ENV: &str = "PR_AGENT_DATA_DIR";

/// Name of the packaged defaults file inside the data directory.
pub const DEFAULTS_FILE: &str = "configuration.toml";

/// A source of environment variables.
///
/// Implemented for a plain map so a test is hermetic, and for [`ProcessEnv`] so a binary reads
/// the real environment. Nothing else in the workspace may call `std::env::vars`.
pub trait EnvSource: Send + Sync + std::fmt::Debug {
    /// Every variable, in a deterministic order.
    fn vars(&self) -> Vec<(String, String)>;
}

/// The process environment.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProcessEnv;

impl EnvSource for ProcessEnv {
    fn vars(&self) -> Vec<(String, String)> {
        let mut variables: Vec<(String, String)> = std::env::vars().collect();
        // `std::env::vars` order is unspecified; sorting keeps a resolution reproducible.
        variables.sort();
        variables
    }
}

impl EnvSource for BTreeMap<String, String> {
    fn vars(&self) -> Vec<(String, String)> {
        self.iter().map(|(key, value)| (key.clone(), value.clone())).collect()
    }
}

/// An environment held in a plain vector, for a test that wants duplicate names or a set order.
#[derive(Debug, Clone, Default)]
pub struct FixedEnv {
    variables: Vec<(String, String)>,
}

impl FixedEnv {
    /// Build from `(name, value)` pairs.
    pub fn new<I, K, V>(variables: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        Self {
            variables: variables
                .into_iter()
                .map(|(key, value)| (key.into(), value.into()))
                .collect(),
        }
    }
}

impl EnvSource for FixedEnv {
    fn vars(&self) -> Vec<(String, String)> {
        self.variables.clone()
    }
}

/// The directory that holds `configuration.toml`.
///
/// `PR_AGENT_DATA_DIR` wins. Both spellings are accepted: the variable may point straight at
/// `pr_agent/settings`, or at the package directory that contains it. When the variable is not
/// set, the repository checkout is used, which is how the workspace itself runs — the TOML files
/// are never copied into `rust/`.
#[must_use]
pub fn resolve_data_dir() -> Option<PathBuf> {
    if let Some(value) = std::env::var_os(DATA_DIR_ENV) {
        let declared = PathBuf::from(value);
        for candidate in [declared.clone(), declared.join("settings")] {
            if candidate.join(DEFAULTS_FILE).is_file() {
                return Some(candidate);
            }
        }
        // Keep the declared path even when it holds no defaults, so the failure names what the
        // deployment configured instead of silently falling back to the checkout.
        return Some(declared);
    }
    search_paths()
        .into_iter()
        .find(|candidate| candidate.join(DEFAULTS_FILE).is_file())
}

/// The repository's own `pr_agent/settings` directory, used as the fallback data directory.
fn search_paths() -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") {
        roots.push(PathBuf::from(manifest));
    }
    if let Ok(current) = std::env::current_dir() {
        roots.push(current);
    }
    let mut candidates = Vec::new();
    for root in roots {
        let mut directory = Some(root.as_path());
        while let Some(current) = directory {
            candidates.push(current.join("pr_agent").join("settings"));
            candidates.push(current.to_path_buf());
            directory = current.parent();
        }
    }
    candidates.dedup();
    candidates
}

/// Read a settings file, reporting a refusal instead of failing the resolution.
///
/// A missing file is a warning: the Python loader logs `Settings file not found: ... Skipping it.`
/// and carries on, and a deployment without `.secrets.toml` is the normal case.
///
/// # Errors
///
/// Returns the [`Rejection`] describing why the file could not be used.
pub fn read_settings_file(path: &Path) -> std::result::Result<String, Rejection> {
    let display = path.display().to_string();
    let metadata = match std::fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(Rejection::MissingFile { path: display });
        }
        Err(error) => {
            return Err(Rejection::Io {
                path: display,
                message: error.to_string(),
            });
        }
    };
    if metadata.is_dir() {
        return Err(Rejection::Io {
            path: display,
            message: "is a directory".to_string(),
        });
    }
    if metadata.len() > MAX_TOML_SIZE_IN_BYTES {
        return Err(Rejection::FileTooLarge { path: display });
    }
    std::fs::read_to_string(path).map_err(|error| Rejection::Io {
        path: display,
        message: error.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_file_is_a_refusal_not_a_failure() {
        let rejection = read_settings_file(Path::new("/nonexistent/.pr_agent.toml"));
        assert!(matches!(rejection, Err(Rejection::MissingFile { .. })));
    }

    #[test]
    fn the_repository_defaults_are_reachable_without_copying_them() {
        let directory = resolve_data_dir().expect("the checkout provides pr_agent/settings");
        let defaults = read_settings_file(&directory.join(DEFAULTS_FILE)).expect("defaults are readable");
        assert!(defaults.contains("[config]"));
    }

    #[test]
    fn an_in_memory_environment_is_usable() {
        let env = FixedEnv::new([("CONFIG__MODEL", "m")]);
        assert_eq!(env.vars().len(), 1);
    }
}
