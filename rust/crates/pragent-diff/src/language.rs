//! Language and extension filtering, driven by `pr_agent/settings/language_extensions.toml`.
//!
//! Port of `pr_agent/algo/language_handler.py`. The language tables are shared data and stay in
//! the Python tree: this crate embeds
//! `pr_agent/settings/language_extensions.toml` at compile time ([`LANGUAGE_EXTENSIONS_TOML`])
//! and never keeps a forked copy. A runtime load reads the same section from the settings
//! snapshot, so a repository override applies to the port the way it applies to Python.

use std::collections::{BTreeMap, BTreeSet};

use pragent_core::{FilePatchInfo, PragentError, Result, ports::SettingsView};
use serde_json::Value;

use crate::settings::{normalize_setting_list, python_str};

/// The shared language table, embedded so the binary works without the Python tree.
pub const LANGUAGE_EXTENSIONS_TOML: &str = include_str!("../../../../pr_agent/settings/language_extensions.toml");

/// Files whose name alone marks them as generated, whatever their extension.
pub const AUTO_GENERATED_FILES_EXACT: [&str; 16] = [
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "composer.lock",
    "Gemfile.lock",
    "poetry.lock",
    "go.sum",
    ".terraform.lock.hcl",
    "uv.lock",
    "Cargo.lock",
    "Pipfile.lock",
    "mix.lock",
    "pubspec.lock",
    "bun.lockb",
    "packages.lock.json",
    "Package.resolved",
];

/// Suffixes of generated or minified files that are never reviewed.
const AUTO_GENERATED_SUFFIXES: [&str; 5] = [".min.js", ".min.css", ".js.map", ".ts.map", ".css.map"];

/// The `[language_extension_map_org]` table, in file order.
///
/// Order matters: the first language that claims an extension wins for an exact match, and a
/// case-folded extension only resolves when exactly one language claims it. The port asserts
/// that the shipped table has no collisions, which is what makes the order unobservable today.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LanguageExtensions {
    entries: Vec<(String, Vec<String>)>,
}

impl LanguageExtensions {
    /// Build the table from ordered `(language, extensions)` pairs.
    #[must_use]
    pub fn from_pairs(entries: Vec<(String, Vec<String>)>) -> Self {
        Self { entries }
    }

    /// Parse the shared table out of its TOML text.
    ///
    /// # Errors
    ///
    /// Returns [`PragentError::Config`] when the text is not TOML or has no
    /// `[language_extension_map_org]` table.
    pub fn from_toml_str(text: &str) -> Result<Self> {
        let document: toml::Value =
            toml::from_str(text).map_err(|error| PragentError::Config(format!("language_extensions.toml: {error}")))?;
        let table = document
            .get("language_extension_map_org")
            .and_then(toml::Value::as_table)
            .ok_or_else(|| {
                PragentError::Config("language_extensions.toml has no [language_extension_map_org] table".to_owned())
            })?;
        let entries = table
            .iter()
            .map(|(language, extensions)| {
                let extensions = extensions
                    .as_array()
                    .map(|items| {
                        items
                            .iter()
                            .filter_map(toml::Value::as_str)
                            .map(ToOwned::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                (language.clone(), extensions)
            })
            .collect();
        Ok(Self { entries })
    }

    /// The table embedded from `pr_agent/settings/language_extensions.toml`.
    ///
    /// # Errors
    ///
    /// Returns [`PragentError::Config`] only if the embedded file is malformed, which a test
    /// rules out.
    pub fn embedded() -> Result<Self> {
        Self::from_toml_str(LANGUAGE_EXTENSIONS_TOML)
    }

    /// Read `language_extension_map_org` from a resolved settings snapshot.
    #[must_use]
    pub fn from_settings(settings: &dyn SettingsView) -> Self {
        let mut entries = Vec::new();
        if let Some(Value::Object(table)) = settings.raw("language_extension_map_org") {
            for (language, extensions) in table {
                let extensions = normalize_setting_list(Some(extensions), false)
                    .iter()
                    .map(python_str)
                    .collect();
                entries.push((language.clone(), extensions));
            }
        }
        Self { entries }
    }

    /// The ordered `(language, extensions)` pairs.
    #[must_use]
    pub fn entries(&self) -> &[(String, Vec<String>)] {
        &self.entries
    }

    /// Build the filename classifier this table describes.
    #[must_use]
    pub fn matcher(&self) -> LanguageFileMatcher<'_> {
        LanguageFileMatcher::new(&self.entries)
    }
}

/// The `[bad_extensions]` table filtered into the extensions never sent for review.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BadExtensions {
    excluded: BTreeMap<String, ()>,
}

impl BadExtensions {
    /// Read `bad_extensions.default`, plus `bad_extensions.extra` when
    /// `config.use_extra_bad_extensions` is set.
    #[must_use]
    pub fn from_settings(settings: &dyn SettingsView) -> Self {
        let default = normalize_setting_list(settings.raw("bad_extensions.default"), false)
            .iter()
            .map(python_str)
            .collect::<Vec<_>>();
        let extra = if settings.get_bool_or("config.use_extra_bad_extensions", false) {
            normalize_setting_list(settings.raw("bad_extensions.extra"), false)
                .iter()
                .map(python_str)
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        Self::from_extensions(default.iter().chain(extra.iter()).map(String::as_str))
    }

    /// Build from extension names, case-insensitively.
    #[must_use]
    pub fn from_extensions<'a>(extensions: impl IntoIterator<Item = &'a str>) -> Self {
        Self {
            excluded: extensions
                .into_iter()
                .map(|extension| (extension.to_lowercase(), ()))
                .collect(),
        }
    }

    /// Whether the extension (without the dot) is excluded.
    #[must_use]
    pub fn contains(&self, extension: &str) -> bool {
        self.excluded.contains_key(&extension.to_lowercase())
    }

    /// Whether a changed file is worth reviewing.
    #[must_use]
    pub fn is_valid_file(&self, filename: &str) -> bool {
        is_valid_file(filename, self)
    }

    /// How many extensions are excluded.
    #[must_use]
    pub fn len(&self) -> usize {
        self.excluded.len()
    }

    /// Whether no extension is excluded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.excluded.is_empty()
    }
}

/// Whether a changed file is worth sending to the model: not a lock file, not minified, and not
/// of a configured bad extension.
#[must_use]
pub fn is_valid_file(filename: &str, bad_extensions: &BadExtensions) -> bool {
    if filename.is_empty() {
        return false;
    }
    let name = filename.replace('\\', "/");
    let name = name.rsplit('/').next().unwrap_or(name.as_str());
    if AUTO_GENERATED_FILES_EXACT.contains(&name) {
        return false;
    }
    let lowered = filename.to_lowercase();
    if AUTO_GENERATED_SUFFIXES.iter().any(|suffix| lowered.ends_with(suffix)) {
        return false;
    }
    // Compare case-insensitively: the excluded set is lowercase.
    let extension = filename.rsplit('.').next().unwrap_or(filename);
    !bad_extensions.contains(extension)
}

/// Split a changed-file list into the files worth reviewing and the names that were dropped.
#[must_use]
pub fn partition_files_by_language_filter(
    files: &[FilePatchInfo],
    bad_extensions: &BadExtensions,
) -> (Vec<FilePatchInfo>, Vec<String>) {
    let mut valid = Vec::with_capacity(files.len());
    let mut filtered_names = Vec::new();
    for file in files {
        if is_valid_file(&file.filename, bad_extensions) {
            valid.push(file.clone());
        } else if !file.filename.is_empty() {
            filtered_names.push(file.filename.clone());
        }
    }
    (valid, filtered_names)
}

/// Drop the files whose name ends with one of the given extensions, ignoring case.
#[must_use]
pub fn filter_files_by_extensions(files: &[FilePatchInfo], extensions: &[String]) -> Vec<FilePatchInfo> {
    let suffixes: Vec<String> = extensions
        .iter()
        .map(|extension| format!(".{}", extension.to_lowercase()))
        .collect();
    files
        .iter()
        .filter(|file| {
            if file.filename.is_empty() {
                return true;
            }
            let lowered = file.filename.to_lowercase();
            !suffixes.iter().any(|suffix| lowered.ends_with(suffix.as_str()))
        })
        .cloned()
        .collect()
}

/// A filename classifier built from the configured language extensions.
#[derive(Debug, Clone, Default)]
pub struct LanguageFileMatcher<'a> {
    exact: BTreeMap<&'a str, &'a str>,
    folded: BTreeMap<String, FoldedLanguage<'a>>,
    max_suffix_depth: usize,
}

#[derive(Debug, Clone, Copy)]
struct FoldedLanguage<'a> {
    language: &'a str,
    /// How many distinct languages claim this folded token.
    claims: usize,
}

impl<'a> LanguageFileMatcher<'a> {
    /// Build the classifier from ordered `(language, extensions)` pairs.
    #[must_use]
    pub fn new(entries: &'a [(String, Vec<String>)]) -> Self {
        let mut exact: BTreeMap<&str, &str> = BTreeMap::new();
        let mut folded: BTreeMap<String, FoldedLanguage<'a>> = BTreeMap::new();
        for (language, extensions) in entries {
            for extension in extensions {
                let token = extension.trim_start_matches('*');
                exact.entry(token).or_insert(language.as_str());
                let folded_token = token.to_lowercase();
                folded
                    .entry(folded_token)
                    .and_modify(|entry| {
                        if entry.language != language.as_str() {
                            entry.claims += 1;
                        }
                    })
                    .or_insert(FoldedLanguage {
                        language: language.as_str(),
                        claims: 1,
                    });
            }
        }
        let max_suffix_depth = exact
            .keys()
            .filter(|token| token.starts_with('.'))
            .map(|token| token.matches('.').count())
            .max()
            .unwrap_or(0);
        Self {
            exact,
            folded,
            max_suffix_depth,
        }
    }

    /// The language of a filename, or `None` when no extension matches.
    ///
    /// The whole name is tried first, so a lock file such as `.terraform.lock.hcl` can be
    /// claimed as one token, then the longest suffixes in order.
    ///
    /// Python folds with `str.casefold()`; the shipped tokens are all ASCII, where `to_lowercase`
    /// agrees with it.
    #[must_use]
    pub fn language_for(&self, filename: &str) -> Option<&'a str> {
        let name = filename.rsplit(['/', '\\']).next().unwrap_or(filename);
        let parts: Vec<&str> = name.split('.').collect();
        let mut candidates: Vec<String> = vec![name.to_owned()];
        let start = parts.len().saturating_sub(self.max_suffix_depth).max(1);
        for index in start..parts.len() {
            candidates.push(format!(".{}", parts[index..].join(".")));
        }
        for candidate in &candidates {
            if let Some(language) = self
                .exact
                .get(candidate.as_str())
                .filter(|language| !language.is_empty())
            {
                return Some(language);
            }
            if let Some(folded) = self.folded.get(&candidate.to_lowercase())
                && folded.claims == 1
            {
                return Some(folded.language);
            }
        }
        None
    }
}

/// Keep only the numeric entries of a provider's `get_languages()` result, in input order.
///
/// PyGithub 2.x adds a `url` string to every entry, and a string cannot be ranked against a size.
#[must_use]
pub fn numeric_languages(languages: &[(String, Value)]) -> Vec<(String, f64)> {
    languages
        .iter()
        .filter_map(|(language, size)| size.as_f64().map(|size| (language.clone(), size)))
        .collect()
}

/// Files grouped under the language they belong to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanguageGroup {
    /// Language name as the provider or the "Other" bucket names it.
    pub language: String,
    /// Files in that language, in input order.
    pub files: Vec<FilePatchInfo>,
}

/// Put the files of the pull request's main languages first and the rest in an "Other" bucket.
///
/// `languages` is the provider's `get_languages()` result as `(name, size)` pairs in the order
/// the provider reported them, because a tie keeps that order.
#[must_use]
pub fn sort_files_by_main_languages(
    languages: &[(String, f64)],
    files: &[FilePatchInfo],
    extensions: &LanguageExtensions,
    bad_extensions: &BadExtensions,
) -> Vec<LanguageGroup> {
    let mut sorted_languages = languages.to_vec();
    sorted_languages.sort_by(|left, right| right.1.partial_cmp(&left.1).unwrap_or(std::cmp::Ordering::Equal));
    let order: Vec<String> = sorted_languages.into_iter().map(|(language, _)| language).collect();

    let configured: BTreeMap<String, &str> = extensions
        .entries()
        .iter()
        .map(|(language, _)| (language.to_lowercase(), language.as_str()))
        .collect();
    let selected: BTreeMap<&str, &str> = order
        .iter()
        .filter_map(|language| {
            configured
                .get(&language.to_lowercase())
                .map(|configured_name| (*configured_name, language.as_str()))
        })
        .collect();

    let (filtered, _) = partition_files_by_language_filter(files, bad_extensions);
    if languages.is_empty() {
        return vec![LanguageGroup {
            language: "Other".to_owned(),
            files: filtered,
        }];
    }

    let matcher = LanguageFileMatcher::new(extensions.entries());
    let mut by_language: Vec<Vec<FilePatchInfo>> = vec![Vec::new(); order.len()];
    let positions: BTreeMap<&str, usize> = order
        .iter()
        .enumerate()
        .map(|(index, language)| (language.as_str(), index))
        .collect();
    // Keyed by name with insertion order kept, like Python's `dict.setdefault`.
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut rest: Vec<FilePatchInfo> = Vec::new();
    for file in filtered {
        let configured_language = matcher.language_for(&file.filename);
        match configured_language
            .and_then(|language| selected.get(language))
            .and_then(|selected_language| positions.get(selected_language))
        {
            Some(index) => by_language[*index].push(file),
            None => {
                if seen.insert(file.filename.clone()) {
                    rest.push(file);
                }
            }
        }
    }

    let mut groups = Vec::new();
    for (index, language) in order.iter().enumerate() {
        let group_files = std::mem::take(&mut by_language[index]);
        if !group_files.is_empty() {
            groups.push(LanguageGroup {
                language: language.clone(),
                files: group_files,
            });
        }
    }
    groups.push(LanguageGroup {
        language: "Other".to_owned(),
        files: rest,
    });
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use pragent_core::EditType;
    use serde_json::json;

    fn file(name: &str) -> FilePatchInfo {
        FilePatchInfo::new(name, "", EditType::Modified)
    }

    #[test]
    fn the_embedded_table_parses() {
        let extensions = LanguageExtensions::embedded().expect("the shared table parses");
        assert!(extensions.entries().len() > 300);
        assert!(extensions.entries().iter().any(|(language, _)| language == "Rust"));
    }

    #[test]
    fn every_shipped_token_resolves_to_its_own_language() {
        // No exact token is claimed by two languages, so the first-wins map is order-independent.
        // A case-folded class can hold two languages (`C` and `C++` both own `.c` after folding),
        // which is why the folded lookup declines a class bigger than one, exactly as Python does:
        // the exact lookup has already decided every name that reaches it.
        let extensions = LanguageExtensions::embedded().expect("the shared table parses");
        let matcher = extensions.matcher();
        let mut exact: BTreeMap<String, String> = BTreeMap::new();
        for (language, tokens) in extensions.entries() {
            for token in tokens {
                let token = token.trim_start_matches('*');
                if let Some(previous) = exact.insert(token.to_owned(), language.clone()) {
                    assert_eq!(&previous, language, "extension {token} is claimed twice");
                }
                // A bare token such as `Makefile` is matched against the whole name.
                let filename = if token.starts_with('.') {
                    format!("name{token}")
                } else {
                    token.to_owned()
                };
                assert_eq!(
                    matcher.language_for(&filename),
                    Some(language.as_str()),
                    "extension {token} of {language}"
                );
            }
        }
        assert_eq!(exact.len(), 871, "the shipped table keeps its extension count");
    }

    #[test]
    fn language_detection_matches_python() {
        let extensions = LanguageExtensions::embedded().expect("the shared table parses");
        let matcher = extensions.matcher();
        assert_eq!(matcher.language_for("src/main.rs"), Some("Rust"));
        assert_eq!(matcher.language_for("src/main.RS"), Some("Rust"));
        assert_eq!(matcher.language_for("a/b/c.py"), Some("Python"));
        assert_eq!(matcher.language_for("notes.unknownext"), None);
        assert_eq!(matcher.language_for("README"), None);
        assert_eq!(matcher.language_for("x.rest.txt"), Some("reStructuredText"));
        assert_eq!(matcher.language_for("a\\b\\c.rs"), Some("Rust"));
        assert_eq!(matcher.language_for("Makefile"), Some("Makefile"));
        assert_eq!(matcher.language_for("dir/Dockerfile"), Some("Dockerfile"));
    }

    #[test]
    fn bad_extensions_drop_generated_files() {
        let bad = BadExtensions::from_settings(&super::super::test_support::settings_from(json!({
            "bad_extensions": {"default": ["lock", "png"], "extra": ["md"]},
            "config": {"use_extra_bad_extensions": true},
        })));
        assert!(!is_valid_file("Cargo.lock", &bad));
        assert!(!is_valid_file("image.PNG", &bad));
        assert!(!is_valid_file("docs/guide.md", &bad));
        assert!(!is_valid_file("app.min.js", &bad));
        assert!(!is_valid_file("package-lock.json", &bad));
        assert!(!is_valid_file("", &bad));
        assert!(is_valid_file("src/main.rs", &bad));
    }

    #[test]
    fn extra_bad_extensions_are_opt_in() {
        let bad = BadExtensions::from_settings(&super::super::test_support::settings_from(json!({
            "bad_extensions": {"default": ["lock"], "extra": ["md"]},
        })));
        assert!(is_valid_file("docs/guide.md", &bad));
        assert!(!is_valid_file("Cargo.lock", &bad));
    }

    #[test]
    fn partitioning_reports_the_dropped_names() {
        let bad = BadExtensions::from_settings(&super::super::test_support::settings_from(json!({
            "bad_extensions": {"default": ["lock"]},
        })));
        let files = vec![file("Cargo.lock"), file("src/main.rs"), file("")];
        let (valid, dropped) = partition_files_by_language_filter(&files, &bad);
        assert_eq!(valid.len(), 1);
        assert_eq!(dropped, ["Cargo.lock"]);
    }

    #[test]
    fn files_are_grouped_by_main_language() {
        let extensions = LanguageExtensions::embedded().expect("the shared table parses");
        let bad = BadExtensions::from_extensions([]);
        let files = vec![file("main.rs"), file("script.py"), file("notes.unknown")];
        let groups = sort_files_by_main_languages(
            &[("Python".to_owned(), 10.0), ("Rust".to_owned(), 90.0)],
            &files,
            &extensions,
            &bad,
        );
        assert_eq!(groups[0].language, "Rust");
        assert_eq!(groups[0].files[0].filename, "main.rs");
        assert_eq!(groups[1].language, "Python");
        assert_eq!(groups[2].language, "Other");
        assert_eq!(groups[2].files[0].filename, "notes.unknown");
    }

    #[test]
    fn without_detected_languages_every_file_is_other() {
        let extensions = LanguageExtensions::embedded().expect("the shared table parses");
        let groups = sort_files_by_main_languages(&[], &[file("main.rs")], &extensions, &BadExtensions::default());
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].language, "Other");
        assert_eq!(groups[0].files.len(), 1);
    }

    #[test]
    fn numeric_languages_keeps_only_numbers() {
        let languages = vec![
            ("Rust".to_owned(), json!(10)),
            ("Shell".to_owned(), json!("not a size")),
            ("Python".to_owned(), json!(2.5)),
        ];
        assert_eq!(
            numeric_languages(&languages),
            [("Rust".to_owned(), 10.0), ("Python".to_owned(), 2.5)]
        );
    }
}
