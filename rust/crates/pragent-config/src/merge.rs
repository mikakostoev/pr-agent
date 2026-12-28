//! Section merge rules, matching `custom_merge_loader` and `_merge_section_keys`.
//!
//! Dynaconf is configured with `merge_enabled = False` and the loader replaces a section with an
//! accumulated table, so overlapping **list and dict values are replaced, never appended**, while
//! sibling keys that the later layer does not mention survive. Key matching is case-insensitive
//! at both levels, exactly like Dynaconf's lookup, so `[Config]` cannot sit beside `[config]`.

use serde_json::{Map, Value};

/// Merge `keys` into the section `section`, keeping every other key of that section.
pub(crate) fn merge_section(root: &mut Map<String, Value>, section: &str, keys: &Map<String, Value>) {
    let wanted = section.to_lowercase();
    let name = root
        .keys()
        .find(|key| key.to_lowercase() == wanted)
        .cloned()
        .unwrap_or_else(|| section.to_string());
    let entry = root.entry(name).or_insert_with(|| Value::Object(Map::new()));
    if !entry.is_object() {
        *entry = Value::Object(Map::new());
    }
    let Value::Object(existing) = entry else {
        return;
    };
    for (key, value) in keys {
        replace_key(existing, key, value.clone());
    }
}

/// Insert `value` at a nested path, replacing the leaf and keeping siblings at every level.
///
/// Used for the `SECTION__KEY` environment form: one variable must not wipe the rest of its
/// section, so this merges instead of calling [`merge_section`] with a whole table.
pub(crate) fn insert_path(root: &mut Map<String, Value>, segments: &[String], value: Value) {
    let Some((first, rest)) = segments.split_first() else {
        return;
    };
    if rest.is_empty() {
        replace_key(root, first, value);
        return;
    }
    let wanted = first.to_lowercase();
    let name = root
        .keys()
        .find(|key| key.to_lowercase() == wanted)
        .cloned()
        .unwrap_or_else(|| first.clone());
    let entry = root.entry(name).or_insert_with(|| Value::Object(Map::new()));
    if !entry.is_object() {
        *entry = Value::Object(Map::new());
    }
    let Value::Object(nested) = entry else {
        return;
    };
    insert_path(nested, rest, value);
}

/// Replace a key case-insensitively, so the effective value never depends on map ordering.
pub(crate) fn replace_key(map: &mut Map<String, Value>, key: &str, value: Value) {
    let wanted = key.to_lowercase();
    let shadowed: Vec<String> = map
        .keys()
        .filter(|existing| existing.to_lowercase() == wanted)
        .cloned()
        .collect();
    for existing in shadowed {
        map.remove(&existing);
    }
    map.insert(key.to_string(), value);
}

/// Read a nested path out of an untrusted document, case-insensitively.
pub(crate) fn nested<'a>(root: &'a Map<String, Value>, section: &str, key: &str) -> Option<&'a Value> {
    let wanted = section.to_lowercase();
    let (_, section_value) = root.iter().find(|(name, _)| name.to_lowercase() == wanted)?;
    let section_object = section_value.as_object()?;
    let wanted_key = key.to_lowercase();
    section_object
        .iter()
        .find(|(name, _)| name.to_lowercase() == wanted_key)
        .map(|(_, value)| value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_values_are_replaced_not_appended() {
        let mut root = serde_json::json!({"config": {"fallback_models": ["a"], "model": "m"}});
        let Value::Object(root) = &mut root else { unreachable!() };
        let keys = serde_json::json!({"fallback_models": ["b"]});
        let Value::Object(keys) = keys else { unreachable!() };
        merge_section(root, "CONFIG", &keys);
        assert_eq!(root["config"]["fallback_models"], serde_json::json!(["b"]));
        assert_eq!(root["config"]["model"], "m");
        assert_eq!(root.len(), 1);
    }

    #[test]
    fn keys_that_differ_only_in_case_are_replaced() {
        let mut root = serde_json::json!({"config": {"Model": "old"}});
        let Value::Object(root) = &mut root else { unreachable!() };
        let keys = serde_json::json!({"model": "new"});
        let Value::Object(keys) = keys else { unreachable!() };
        merge_section(root, "config", &keys);
        let Value::Object(section) = &root["config"] else {
            unreachable!()
        };
        assert_eq!(section.len(), 1);
        assert_eq!(section["model"], "new");
    }

    #[test]
    fn environment_paths_keep_siblings() {
        let mut root = serde_json::json!({"pr_reviewer": {"require_score_review": true, "extra": 1}});
        let Value::Object(root) = &mut root else { unreachable!() };
        insert_path(
            root,
            &["PR_REVIEWER".to_string(), "REQUIRE_SCORE_REVIEW".to_string()],
            Value::Bool(false),
        );
        assert_eq!(
            nested(root, "pr_reviewer", "require_score_review"),
            Some(&Value::Bool(false))
        );
        assert_eq!(nested(root, "pr_reviewer", "extra"), Some(&Value::from(1)));
        let section = root.get("pr_reviewer").and_then(Value::as_object).expect("one section");
        // The existing key is replaced, not shadowed by a differently cased sibling.
        assert_eq!(section.len(), 2);
    }

    #[test]
    fn a_wider_environment_path_nests() {
        let mut root = Map::new();
        insert_path(&mut root, &["A".into(), "B".into(), "C".into()], Value::from(1));
        assert_eq!(Value::Object(root), serde_json::json!({"A": {"B": {"C": 1}}}));
    }
}
