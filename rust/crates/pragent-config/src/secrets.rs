//! Secrets loading, matching `apply_secrets_to_config` and the `.secrets.toml` loader entries.
//!
//! Python loads two gitignored files and then fills them in **only where the current value is
//! absent or empty**, so environment variables always win. A missing file is logged as a warning
//! and never fails a command: most deployments have no `.secrets.toml` at all.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::merge::{insert_path, nested};
use crate::security::{Rejection, validate_file_security};
use crate::source::read_settings_file;

/// The gitignored files consulted for secrets, in load order.
///
/// The second path is relative to the first one's parent: `pr_agent/settings/.secrets.toml` and
/// `pr_agent/settings_prod/.secrets.toml`, matching `config_loader.settings_files`.
#[must_use]
pub fn secret_files(data_dir: &Path) -> [PathBuf; 2] {
    [
        data_dir.join(".secrets.toml"),
        data_dir.join("..").join("settings_prod").join(".secrets.toml"),
    ]
}

/// Secrets and the refusals met while reading them.
#[derive(Debug, Clone, Default)]
pub struct Secrets {
    /// Accepted sections in load order; a later file wins for a key it repeats.
    pub sections: Vec<(String, Map<String, Value>)>,
    /// Files that were missing, unreadable, malformed or carried a forbidden directive.
    pub rejections: Vec<Rejection>,
}

impl Secrets {
    /// Whether any secret was loaded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sections.is_empty()
    }
}

/// Read every secrets file under `data_dir`, newest last.
///
/// Values are never logged or returned in a diagnostic: a secret that a file got wrong is only
/// ever reported by name.
#[must_use]
pub fn load(data_dir: &Path) -> Secrets {
    let mut secrets = Secrets::default();
    for path in secret_files(data_dir) {
        let text = match read_settings_file(&path) {
            Ok(text) => text,
            Err(rejection) => {
                secrets.rejections.push(rejection);
                continue;
            }
        };
        let document = match toml::from_str::<toml::Value>(&text) {
            Ok(document) => document,
            Err(error) => {
                secrets.rejections.push(Rejection::MalformedToml {
                    message: error.message().to_string(),
                });
                continue;
            }
        };
        if let Err(rejection) = validate_file_security(&document) {
            secrets.rejections.push(rejection);
            continue;
        }
        let value = crate::coerce::from_toml(&document);
        let Value::Object(root) = value else {
            secrets.rejections.push(Rejection::MalformedToml {
                message: "secrets root is not a table".to_string(),
            });
            continue;
        };
        for (section, contents) in root {
            let Value::Object(contents) = contents else {
                continue;
            };
            accumulate(&mut secrets.sections, section, contents);
        }
    }
    secrets
}

/// Fold a section from a later file into the one already read.
///
/// `custom_merge_loader` accumulates `accumulated_data[section][field]` across files and calls
/// `set()` once, so `settings_prod/.secrets.toml` wins for a key the local file also sets.
fn accumulate(sections: &mut Vec<(String, Map<String, Value>)>, section: String, contents: Map<String, Value>) {
    let wanted = section.to_lowercase();
    if let Some((_, existing)) = sections.iter_mut().find(|(name, _)| name.to_lowercase() == wanted) {
        for (key, value) in contents {
            crate::merge::replace_key(existing, &key, value);
        }
        return;
    }
    sections.push((section, contents));
}

/// Fill a secret value only where the settings tree has nothing yet.
///
/// This is the `if current_value is None or current_value == ""` guard: a value the host already
/// supplied through the environment or a trusted file is never replaced by a file on disk.
pub(crate) fn fill_missing(root: &mut Map<String, Value>, section: &str, key: &str, value: &Value) {
    let occupied = nested(root, section, key).is_some_and(|current| match current {
        Value::Null => false,
        Value::String(text) => !text.is_empty(),
        _ => true,
    });
    if occupied {
        return;
    }
    insert_path(root, &[section.to_string(), key.to_string()], value.clone());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_paths_match_the_loader_file_list() {
        let paths = secret_files(Path::new("/srv/pr_agent/settings"));
        assert_eq!(paths[0], Path::new("/srv/pr_agent/settings/.secrets.toml"));
        assert_eq!(
            paths[1],
            Path::new("/srv/pr_agent/settings/../settings_prod/.secrets.toml")
        );
    }

    #[test]
    fn a_missing_secrets_directory_is_only_a_rejection() {
        let secrets = load(Path::new("/nonexistent/settings"));
        assert!(secrets.is_empty());
        assert_eq!(secrets.rejections.len(), 2);
        assert!(
            secrets
                .rejections
                .iter()
                .all(|rejection| matches!(rejection, Rejection::MissingFile { .. }))
        );
    }

    #[test]
    fn existing_values_are_never_replaced() {
        let mut root = serde_json::json!({"openai": {"key": "from-env", "api_type": ""}});
        let Value::Object(root) = &mut root else { unreachable!() };
        fill_missing(root, "openai", "key", &Value::String("from-file".into()));
        assert_eq!(root["openai"]["key"], "from-env");
        fill_missing(root, "openai", "api_type", &Value::String("azure".into()));
        assert_eq!(root["openai"]["api_type"], "azure");
        fill_missing(root, "openai", "model", &Value::String("gpt".into()));
        assert_eq!(root["openai"]["model"], "gpt");
    }
}
