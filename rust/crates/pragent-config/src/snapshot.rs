//! The resolved settings snapshot and its dotted-path view.
//!
//! A snapshot is one request's settings: two concurrent webhooks resolve separately, each puts
//! its own snapshot into `RequestContext::settings`, and a clone shares the same immutable
//! allocation. Nothing here reads the environment or a file, so a command can hold the snapshot
//! for as long as it needs without re-reading configuration that may have changed underneath it.

use std::sync::Arc;

use pragent_core::ports::SettingsView;
use serde_json::Value;

/// One request's resolved settings.
///
/// Cloning is an `Arc` bump, so handing the snapshot to a `RequestContext` and to a command
/// costs nothing and cannot interleave with another request's resolution.
#[derive(Clone, Debug, PartialEq)]
pub struct SettingsSnapshot {
    inner: Arc<Value>,
}

impl SettingsSnapshot {
    /// Wrap a resolved settings tree.
    #[must_use]
    pub fn new(value: Value) -> Self {
        Self { inner: Arc::new(value) }
    }

    /// The whole tree, for serialisation or a deep comparison in a test.
    #[must_use]
    pub fn as_value(&self) -> &Value {
        &self.inner
    }

    /// The shared tree, ready for `RequestContext::with_settings`.
    #[must_use]
    pub fn shared(&self) -> Arc<Value> {
        Arc::clone(&self.inner)
    }

    /// Whether two snapshots are the same allocation.
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// A dotted-path read, ignoring case at every level.
    #[must_use]
    pub fn get(&self, dotted_path: &str) -> Option<&Value> {
        lookup(&self.inner, dotted_path)
    }
}

impl SettingsView for SettingsSnapshot {
    fn raw(&self, dotted_path: &str) -> Option<&Value> {
        lookup(&self.inner, dotted_path)
    }
}

/// Walk a dotted path, matching Dynaconf's case-insensitive attribute lookup.
///
/// A section or key that differs only in case from the one asked for is found, which is why a
/// repository file may write `[Config]` while a call site reads `config.model`.
fn lookup<'a>(value: &'a Value, dotted_path: &str) -> Option<&'a Value> {
    if dotted_path.is_empty() {
        return None;
    }
    let mut current = value;
    for segment in dotted_path.split('.') {
        if segment.is_empty() {
            return None;
        }
        let Value::Object(map) = current else {
            return None;
        };
        let wanted = segment.to_lowercase();
        current = map
            .iter()
            .find(|(key, _)| key.to_lowercase() == wanted)
            .map(|(_, value)| value)?;
    }
    Some(current)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot() -> SettingsSnapshot {
        SettingsSnapshot::new(serde_json::json!({
            "config": {"model": "gpt", "max_tokens": 10},
            "PR_REVIEWER": {"require_score_review": true},
        }))
    }

    #[test]
    fn lookups_ignore_case_like_dynaconf() {
        let settings = snapshot();
        assert_eq!(settings.get("config.model"), Some(&Value::String("gpt".into())));
        assert_eq!(settings.get("CONFIG.MODEL"), Some(&Value::String("gpt".into())));
        assert_eq!(
            settings.get("pr_reviewer.REQUIRE_SCORE_REVIEW"),
            Some(&Value::Bool(true))
        );
        assert!(settings.get("config.missing").is_none());
        assert!(settings.get("config.model.deeper").is_none());
        assert!(settings.get("").is_none());
        assert!(settings.get("config..model").is_none());
    }

    #[test]
    fn the_port_helpers_read_each_shape() {
        let settings = snapshot();
        assert_eq!(settings.get_i64("config.max_tokens"), Some(10));
        assert_eq!(settings.get_str("config.max_tokens").as_deref(), Some("10"));
        assert!(settings.get_bool_or("pr_reviewer.require_score_review", false));
        assert!(!settings.get_bool_or("pr_reviewer.require_security_review", false));
    }

    #[test]
    fn cloning_shares_one_allocation() {
        let settings = snapshot();
        let clone = settings.clone();
        assert!(settings.ptr_eq(&clone));
        assert!(Arc::ptr_eq(&settings.shared(), &clone.shared()));
    }
}
