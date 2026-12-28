//! Ignore filtering: `[ignore] regex` patterns and globs, plus the generated-code globs.
//!
//! Port of `pr_agent/algo/file_filter.py` together with the pattern-budget half of
//! `pr_agent/algo/user_regex.py`.
//!
//! Two rules carry over from the Python tree and are enforced here rather than documented only:
//!
//! * A user-supplied pattern is length- and repeat-capped **before** it is compiled, so a
//!   settings file cannot make compilation expensive.
//! * Every matcher is linear-time in the length of the path. Rust's `regex` engine guarantees
//!   that by construction, so the per-match timeout the Python `regex` module needs has no Rust
//!   equivalent; the shared budget stays as a cooperative deadline that stops a pattern from
//!   being matched for the rest of a filter pass.
//!
//! Filtering is best effort. `complete` is `false` when a rule could not be evaluated, and the
//! caller then treats the ignore decision as unknown rather than assuming the list is complete;
//! Python reports the same signal for the same reasons.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use pragent_core::{FilePatchInfo, ports::SettingsView};
use regex::Regex;
use serde_json::Value;

use crate::settings::{normalize_setting_list, python_truthy};

/// The bounds that keep glob translation and user-pattern compilation cheap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilterCaps;

impl FilterCaps {
    /// How many whole `**/` segments one glob may enumerate variants for.
    pub const MAX_ENUMERATED_GLOBSTARS: usize = 6;
    /// How many extra regexes the variant enumeration may add.
    pub const MAX_IGNORE_GLOB_VARIANT_REGEXES: usize = 256;
    /// Globs longer than this are not expanded into zero-directory variants.
    pub const MAX_EXPANDED_GLOB_LENGTH: usize = 256;
    /// Longest glob accepted at all; longer ones are skipped with a warning.
    pub const MAX_GLOB_LENGTH: usize = 1024;
    /// Longest user-supplied regex accepted at all, matching the glob cap.
    pub const USER_REGEX_MAX_LENGTH: usize = 1024;
    /// The counted repeats of one user pattern may not multiply past this.
    pub const USER_REGEX_MAX_REPEAT_PRODUCT: u64 = 10_000;
    /// Total time one filter pass may spend matching user patterns.
    pub const USER_REGEX_BUDGET: Duration = Duration::from_secs(1);
}

/// Why a user-supplied pattern was rejected. Every variant is handled like an invalid pattern:
/// the pattern is skipped and the filter pass reports itself incomplete.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum UserPatternError {
    /// The pattern is longer than [`FilterCaps::USER_REGEX_MAX_LENGTH`].
    #[error("pattern is {length} characters long; the limit is {limit}")]
    TooLong {
        /// Length of the rejected pattern in characters.
        length: usize,
        /// The cap that was exceeded.
        limit: usize,
    },
    /// The counted repeats multiply past [`FilterCaps::USER_REGEX_MAX_REPEAT_PRODUCT`].
    #[error("pattern repeats more than {limit} times in total")]
    TooRepetitive {
        /// The cap that was exceeded.
        limit: u64,
    },
    /// The engine rejected the pattern.
    #[error("invalid pattern: {0}")]
    Invalid(String),
}

/// `\{(\d+)(?:,\d*)?\}`: the counted repeats whose product is bounded before compiling.
static RE_COUNTED_REPEAT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\{(\d+)(?:,\d*)?\}").expect("the counted-repeat pattern is a fixed literal"));

/// Cap and compile a user-supplied pattern.
///
/// # Errors
///
/// Returns [`UserPatternError`] when the pattern is too long, repeats too much, or does not
/// compile. Callers treat every variant the same way: skip the pattern and report the filter
/// pass as incomplete.
pub fn compile_user_regex(pattern: &str) -> Result<Regex, UserPatternError> {
    let length = pattern.chars().count();
    if length > FilterCaps::USER_REGEX_MAX_LENGTH {
        return Err(UserPatternError::TooLong {
            length,
            limit: FilterCaps::USER_REGEX_MAX_LENGTH,
        });
    }
    let mut repeats: u64 = 1;
    for counted in RE_COUNTED_REPEAT.captures_iter(pattern) {
        let count = counted
            .get(1)
            .and_then(|value| value.as_str().parse::<u64>().ok())
            .unwrap_or(1)
            .max(1);
        repeats = repeats.saturating_mul(count);
        if repeats > FilterCaps::USER_REGEX_MAX_REPEAT_PRODUCT {
            return Err(UserPatternError::TooRepetitive {
                limit: FilterCaps::USER_REGEX_MAX_REPEAT_PRODUCT,
            });
        }
    }
    Regex::new(pattern).map_err(|error| UserPatternError::Invalid(error.to_string()))
}

/// One time budget shared by the user-pattern matches of a single filter pass.
#[derive(Debug)]
pub struct UserRegexBudget {
    deadline: Instant,
    timed_out: BTreeSet<String>,
}

impl Default for UserRegexBudget {
    fn default() -> Self {
        Self::new()
    }
}

impl UserRegexBudget {
    /// A budget with the configured total.
    #[must_use]
    pub fn new() -> Self {
        Self::with_budget(FilterCaps::USER_REGEX_BUDGET)
    }

    /// A budget that expires after `budget`.
    #[must_use]
    pub fn with_budget(budget: Duration) -> Self {
        Self {
            deadline: Instant::now() + budget,
            timed_out: BTreeSet::new(),
        }
    }

    /// Whether any pattern ran out of time, which makes the pass incomplete.
    #[must_use]
    pub fn timed_out(&self) -> bool {
        !self.timed_out.is_empty()
    }

    /// Whether the shared deadline has passed.
    #[must_use]
    pub fn expired(&self) -> bool {
        Instant::now() >= self.deadline
    }

    /// Match `pattern` against `text`, treating a pattern that ran out of time as no match.
    ///
    /// A pattern that runs out of time is skipped for the rest of the pass so it cannot spend the
    /// budget of the others.
    pub fn run_match(&mut self, pattern: &Regex, text: &str) -> bool {
        let key = pattern.as_str().to_owned();
        if self.timed_out.contains(&key) {
            return false;
        }
        if self.expired() {
            tracing::warn!(
                pattern = key.as_str(),
                "pattern in 'ignore.regex' ran out of time and was treated as not matching"
            );
            self.timed_out.insert(key);
            return false;
        }
        pattern.is_match(text)
    }
}

/// Split a string `ignore.glob` value into glob patterns.
///
/// A bracketed value is a list wrapper, so one leading and one trailing bracket are removed. A
/// comma inside a bracket expression belongs to the pattern, so only top-level commas separate
/// patterns.
#[must_use]
pub fn split_glob_patterns(value: &str) -> Vec<String> {
    let text = value.trim();
    let text = if text.starts_with('[') && text.ends_with(']') && text.chars().count() >= 2 {
        &text[1..text.len() - 1]
    } else {
        text
    };
    let characters: Vec<char> = text.chars().collect();
    let last_close = characters.iter().rposition(|character| *character == ']');
    let mut patterns = Vec::new();
    let mut start = 0;
    let mut index = 0;
    while index < characters.len() {
        if characters[index] == '[' {
            let end = index + 2 + usize::from(characters.get(index + 1) == Some(&'!'));
            if last_close.is_some_and(|close| end <= close) {
                let mut close = end;
                while close < characters.len() && characters[close] != ']' {
                    close += 1;
                }
                index = close;
            }
        } else if characters[index] == ',' {
            patterns.push(characters[start..index].iter().collect::<String>());
            start = index + 1;
        }
        index += 1;
    }
    patterns.push(characters[start..].iter().collect::<String>());
    patterns
        .into_iter()
        .map(|pattern| pattern.trim().to_owned())
        .filter(|pattern| !pattern.is_empty())
        .collect()
}

/// Translate a glob into a linear-time regular expression with Python `fnmatch` semantics.
///
/// `*` matches any run of characters including `/` (fnmatch is not a path glob), `?` matches one
/// character, `[...]` is a character class with `!` negation, and everything else is literal. The
/// result is anchored at both ends, so it decides a whole path the way `re.match` plus `\Z` does.
#[must_use]
pub fn translate_glob(pattern: &str) -> String {
    let characters: Vec<char> = pattern.chars().collect();
    let mut translated = String::with_capacity(pattern.len() + 8);
    let mut index = 0;
    while index < characters.len() {
        match characters[index] {
            '*' => {
                translated.push_str(".*");
                while characters.get(index) == Some(&'*') {
                    index += 1;
                }
                continue;
            }
            '?' => translated.push('.'),
            '[' => match translate_character_class(&characters, index) {
                Some((fragment, next)) => {
                    translated.push_str(&fragment);
                    index = next;
                    continue;
                }
                None => translated.push_str("\\["),
            },
            other => translated.push_str(&regex::escape(&other.to_string())),
        }
        index += 1;
    }
    format!(r"\A(?s:{translated})\z")
}

/// Translate one `[...]` class, returning the fragment and the index after the closing bracket.
///
/// A `None` result means the class is unterminated, which fnmatch treats as a literal `[`.
fn translate_character_class(characters: &[char], start: usize) -> Option<(String, usize)> {
    let length = characters.len();
    let mut close = start + 1;
    if characters.get(close) == Some(&'!') {
        close += 1;
    }
    if characters.get(close) == Some(&']') {
        close += 1;
    }
    while close < length && characters[close] != ']' {
        close += 1;
    }
    if close >= length {
        return None;
    }

    let mut content_start = start + 1;
    let mut stuff: String = characters[content_start..close].iter().collect();
    if stuff.contains('-') {
        // Rebuild the class from ranges so a reversed range cannot reach the engine.
        let mut chunks: Vec<String> = Vec::new();
        let mut cursor = if characters[content_start] == '!' {
            content_start + 2
        } else {
            content_start + 1
        };
        loop {
            let found = (cursor..close).find(|index| characters[*index] == '-');
            let Some(dash) = found else { break };
            chunks.push(characters[content_start..dash].iter().collect());
            content_start = dash + 1;
            cursor = dash + 3;
        }
        let tail: String = characters[content_start..close].iter().collect();
        if tail.is_empty() {
            if let Some(last) = chunks.last_mut() {
                last.push('-');
            }
        } else {
            chunks.push(tail);
        }
        for index in (1..chunks.len()).rev() {
            let previous_last = chunks[index - 1].chars().last();
            let current_first = chunks[index].chars().next();
            if let (Some(previous_last), Some(current_first)) = (previous_last, current_first)
                && previous_last > current_first
            {
                // Remove the impossible range, keeping the characters around it.
                let mut merged: String = chunks[index - 1].chars().collect();
                merged.pop();
                merged.extend(chunks[index].chars().skip(1));
                chunks[index - 1] = merged;
                chunks.remove(index);
            }
        }
        stuff = chunks
            .iter()
            .map(|chunk| chunk.replace('\\', "\\\\").replace('-', "\\-"))
            .collect::<Vec<_>>()
            .join("-");
    } else {
        stuff = stuff.replace('\\', "\\\\");
    }
    // Escape the set-operation characters, which have no meaning here.
    let mut escaped = String::with_capacity(stuff.len());
    for character in stuff.chars() {
        if matches!(character, '&' | '~' | '|') {
            escaped.push('\\');
        }
        escaped.push(character);
    }
    let fragment = if escaped.is_empty() {
        // An impossible range never matches; this is Python's `(?!)` without lookahead.
        "[^\\s\\S]".to_owned()
    } else if escaped == "!" {
        // A negated empty class matches any character.
        ".".to_owned()
    } else if let Some(negated) = escaped.strip_prefix('!') {
        format!("[^{negated}]")
    } else if escaped.starts_with('^') || escaped.starts_with('[') {
        format!("[\\{escaped}]")
    } else {
        format!("[{escaped}]")
    };
    Some((fragment, close + 1))
}

/// Locate whole `**/` segments, outside fnmatch bracket expressions.
fn globstar_offsets(pattern: &[char]) -> Vec<usize> {
    let mut offsets = Vec::new();
    let last_close = pattern.iter().rposition(|character| *character == ']');
    let mut index = 0;
    while index < pattern.len() {
        if pattern[index] == '[' {
            let mut end = index + 1;
            if pattern.get(end) == Some(&'!') {
                end += 1;
            }
            end += 1;
            if last_close.is_some_and(|close| end <= close) {
                while end < pattern.len() && pattern[end] != ']' {
                    end += 1;
                }
                index = end + 1;
            } else {
                index += 1;
            }
        } else if pattern[index..].starts_with(&['*', '*', '/']) && (index == 0 || pattern[index - 1] == '/') {
            offsets.push(index);
            index += 3;
        } else {
            index += 1;
        }
    }
    offsets
}

/// Translate a list of globs into regexes, reporting whether every glob was fully expanded.
///
/// A glob starting with `**/` also matches without the prefix, and each whole `**/` segment is
/// enumerated as present or absent, bounded by [`FilterCaps`]. A bounded omission is reported in
/// the returned flag so the caller does not claim the ignore list was fully applied.
#[must_use]
pub fn translate_globs_to_regexes(globs: &[Value]) -> (Vec<String>, bool) {
    let mut complete = true;
    let mut regexes: Vec<String> = Vec::new();
    let mut expandable: Vec<(Vec<String>, Vec<usize>)> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut skipped = 0_usize;
    let mut skipped_long = 0_usize;
    let mut variants = 0_usize;

    for pattern in globs {
        let Value::String(pattern) = pattern else {
            complete = false;
            tracing::warn!("skipping non-string ignore glob; other ignore rules still apply");
            continue;
        };
        if !seen.insert(pattern.clone()) {
            continue;
        }
        if pattern.chars().count() > FilterCaps::MAX_GLOB_LENGTH {
            skipped_long += 1;
            continue;
        }
        // Keep every configured glob and its existing root-level form before spending any quota.
        let forms: Vec<&str> = match pattern.strip_prefix("**/") {
            Some(root_level) => vec![pattern.as_str(), root_level],
            None => vec![pattern.as_str()],
        };
        for form in forms {
            if form.is_empty() {
                continue;
            }
            let translation = translate_glob(form);
            if !regexes.contains(&translation) {
                regexes.push(translation);
            }
        }

        let characters: Vec<char> = pattern.chars().collect();
        let offsets = globstar_offsets(&characters);
        if offsets.len() > FilterCaps::MAX_ENUMERATED_GLOBSTARS
            || (!offsets.is_empty() && pattern.chars().count() > FilterCaps::MAX_EXPANDED_GLOB_LENGTH)
        {
            skipped += 1;
            continue;
        }
        if !offsets.is_empty() {
            let segments: Vec<String> = pattern.split('/').map(ToOwned::to_owned).collect();
            let globstars = offsets
                .iter()
                .map(|offset| {
                    characters[..*offset]
                        .iter()
                        .filter(|character| **character == '/')
                        .count()
                })
                .collect();
            expandable.push((segments, globstars));
        }
    }

    for (segments, globstars) in expandable {
        for mask in 1..(1_u32 << globstars.len()) {
            let dropped: BTreeSet<usize> = globstars
                .iter()
                .enumerate()
                .filter(|(bit, _)| (mask >> bit) & 1 == 1)
                .map(|(_, index)| *index)
                .collect();
            let variant = segments
                .iter()
                .enumerate()
                .filter(|(index, _)| !dropped.contains(index))
                .map(|(_, segment)| segment.as_str())
                .collect::<Vec<_>>()
                .join("/");
            if variant.is_empty() {
                continue;
            }
            let translation = translate_glob(&variant);
            if regexes.contains(&translation) {
                continue;
            }
            if variants >= FilterCaps::MAX_IGNORE_GLOB_VARIANT_REGEXES {
                skipped += 1;
                break;
            }
            regexes.push(translation);
            variants += 1;
        }
    }
    if skipped > 0 {
        tracing::warn!(
            globs = skipped,
            "skipped zero-directory '**/' variants of some ignore globs"
        );
    }
    if skipped_long > 0 {
        tracing::warn!(
            globs = skipped_long,
            max_length = FilterCaps::MAX_GLOB_LENGTH,
            "skipped ignore globs that are too long"
        );
    }
    (regexes, complete && skipped == 0 && skipped_long == 0)
}

/// Which provider's changed-file shape the filter is looking at.
///
/// Python branches on the provider object to read a path out of a dict, a diff object or a plain
/// filename. The port carries one [`FilePatchInfo`] shape, so the variants differ only in which
/// field names the path and whether a missing path keeps the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FilterPlatform {
    /// GitHub, and the providers shaped like it.
    Github,
    /// AWS CodeCommit.
    CodeCommit,
    /// A local checkout.
    Local,
    /// A supplied patch.
    PlainDiff,
    /// A pasted diff.
    Mosaico,
    /// Bitbucket Cloud.
    Bitbucket,
    /// Bitbucket Server.
    BitbucketServer,
    /// GitLab.
    Gitlab,
    /// Azure DevOps, whose paths carry a leading slash.
    Azure,
    /// Gitea.
    Gitea,
    /// Gerrit.
    Gerrit,
    /// A provider the port does not model; no filtering is applied.
    Other(String),
}

impl FilterPlatform {
    /// The path this platform matches ignore patterns against.
    ///
    /// `None` drops the file, which is what Python's `f.filename and not r.match(...)` does for an
    /// empty filename on the platforms that require one.
    #[must_use]
    pub fn path<'a>(&self, file: &'a FilePatchInfo) -> Option<Cow<'a, str>> {
        match self {
            // Azure DevOps returns item paths with a leading slash. The patterns are anchored,
            // so strip it before matching; otherwise no pattern ever matches on Azure.
            Self::Azure => Some(Cow::Owned(file.filename.trim_start_matches('/').to_owned())),
            Self::Gitea => Some(Cow::Borrowed(file.filename.as_str())),
            Self::Bitbucket | Self::Gitlab | Self::Gerrit => {
                let path = if file.filename.is_empty() {
                    file.old_filename.as_deref()
                } else {
                    Some(file.filename.as_str())
                };
                path.filter(|path| !path.is_empty()).map(Cow::Borrowed)
            }
            _ => (!file.filename.is_empty()).then_some(Cow::Borrowed(file.filename.as_str())),
        }
    }

    /// Whether ignore filtering is implemented for this platform at all.
    #[must_use]
    pub fn supported(&self) -> bool {
        !matches!(self, Self::Other(_))
    }
}

impl fmt::Display for FilterPlatform {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Github => "github",
            Self::CodeCommit => "codecommit",
            Self::Local => "local",
            Self::PlainDiff => "plain_diff",
            Self::Mosaico => "mosaico",
            Self::Bitbucket => "bitbucket",
            Self::BitbucketServer => "bitbucket_server",
            Self::Gitlab => "gitlab",
            Self::Azure => "azure",
            Self::Gitea => "gitea",
            Self::Gerrit => "gerrit",
            Self::Other(name) => name,
        };
        formatter.write_str(name)
    }
}

/// The compiled ignore rules of one settings snapshot.
#[derive(Debug)]
pub struct IgnoreFilter {
    patterns: Vec<IgnorePattern>,
    budget: UserRegexBudget,
}

#[derive(Debug)]
struct IgnorePattern {
    regex: Regex,
    /// User patterns come from `ignore.regex` and run under the shared budget.
    user_supplied: bool,
}

impl IgnoreFilter {
    /// Build the filter from a settings snapshot, reporting whether every rule was usable.
    ///
    /// A missing `ignore.regex` or `ignore.glob` is treated as no rules rather than as an error;
    /// a rule that is present but unusable makes the pass incomplete, so the caller knows the
    /// file list may still hold files the rules were meant to exclude.
    #[must_use]
    pub fn from_settings(settings: &dyn SettingsView) -> (Self, bool) {
        Self::build(settings, UserRegexBudget::new())
    }

    /// Build the filter with an explicit budget, which a test uses to reach the timed-out path.
    #[must_use]
    pub fn build(settings: &dyn SettingsView, budget: UserRegexBudget) -> (Self, bool) {
        let mut complete = true;

        let (mut patterns, regex_complete) = setting_as_list(settings.raw("ignore.regex"));
        complete &= regex_complete;
        let user_pattern_count = patterns.len();

        let glob_list = match settings.raw("ignore.glob") {
            Some(Value::String(text)) => split_glob_patterns(text)
                .into_iter()
                .map(Value::String)
                .collect::<Vec<_>>(),
            Some(Value::Array(items)) => items.clone(),
            Some(Value::Null) | None => Vec::new(),
            Some(other) => {
                complete = false;
                vec![other.clone()]
            }
        };
        let (glob_patterns, glob_complete) = translate_globs_to_regexes(&glob_list);
        complete &= glob_complete;
        patterns.extend(glob_patterns.into_iter().map(Value::String));

        let (generators, generators_complete) = generator_names(settings);
        complete &= generators_complete;
        for generator in generators {
            let (list, list_complete) = setting_as_list(settings.raw(&format!("generated_code.{generator}")));
            let (translated, translated_complete) = translate_globs_to_regexes(&list);
            complete &= list_complete && translated_complete;
            patterns.extend(translated.into_iter().map(Value::String));
        }

        let mut compiled = Vec::with_capacity(patterns.len());
        for (index, pattern) in patterns.iter().enumerate() {
            let Value::String(pattern) = pattern else {
                complete = false;
                tracing::warn!("skipping non-string ignore regex; other ignore rules still apply");
                continue;
            };
            let user_supplied = index < user_pattern_count;
            let result = if user_supplied {
                compile_user_regex(pattern)
            } else {
                Regex::new(pattern).map_err(|error| UserPatternError::Invalid(error.to_string()))
            };
            match result {
                Ok(regex) => compiled.push(IgnorePattern { regex, user_supplied }),
                Err(error) => {
                    complete = false;
                    tracing::warn!(pattern, %error, "skipping an invalid ignore pattern");
                }
            }
        }
        (
            Self {
                patterns: compiled,
                budget,
            },
            complete,
        )
    }

    /// Whether any pattern matched `path`. A pattern that ran out of time does not match.
    pub fn matches(&mut self, path: &str) -> bool {
        let Self { patterns, budget } = self;
        for pattern in patterns.iter() {
            let matched = if pattern.user_supplied {
                budget.run_match(&pattern.regex, path)
            } else {
                pattern.regex.is_match(path)
            };
            if matched {
                return true;
            }
        }
        false
    }

    /// Whether any rule was compiled. With no rules Python never enters its per-pattern loop, so
    /// even a file without a path stays in the list.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    /// Whether a user pattern ran out of time during this pass.
    #[must_use]
    pub fn timed_out(&self) -> bool {
        self.budget.timed_out()
    }
}

/// `config.ignore_language_framework`, which names the `[generated_code]` tables to apply.
fn generator_names(settings: &dyn SettingsView) -> (Vec<String>, bool) {
    match settings.raw("config.ignore_language_framework") {
        Some(Value::Array(items)) => {
            let mut complete = true;
            let names = items
                .iter()
                .filter_map(|item| match item {
                    Value::String(name) => Some(name.clone()),
                    _ => {
                        complete = false;
                        None
                    }
                })
                .collect();
            (names, complete)
        }
        Some(Value::String(_)) => {
            tracing::warn!("'ignore_language_framework' should be a list; skipping language framework filtering");
            (Vec::new(), false)
        }
        Some(Value::Object(entries)) => (entries.keys().cloned().collect(), false),
        Some(Value::Null) | None => (Vec::new(), true),
        Some(_) => (Vec::new(), false),
    }
}

/// `_setting_as_list`: a string or a list is used as is, a table keeps its keys but is reported
/// as unexpected, and any other value is dropped with a warning.
fn setting_as_list(value: Option<&Value>) -> (Vec<Value>, bool) {
    match value {
        Some(Value::String(_)) | Some(Value::Array(_)) => (normalize_setting_list(value, false), true),
        Some(Value::Object(entries)) => (entries.keys().map(|key| Value::String(key.clone())).collect(), false),
        Some(other) if python_truthy(Some(other)) => {
            tracing::warn!("skipping a setting that is not a string or a list of strings");
            (Vec::new(), false)
        }
        _ => (Vec::new(), true),
    }
}

/// The result of one filter pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilteredFiles {
    /// Files that survived the ignore rules, in their original order.
    pub files: Vec<FilePatchInfo>,
    /// Whether every ignore rule was evaluated. `false` means the list may still hold files the
    /// rules were meant to exclude.
    pub complete: bool,
}

/// Filter a changed-file list with every configured ignore rule.
///
/// This is `filter_ignored_with_status`: the returned list is best effort and the flag says
/// whether all rules were evaluated.
#[must_use]
pub fn filter_ignored_with_status(
    files: &[FilePatchInfo],
    platform: &FilterPlatform,
    settings: &dyn SettingsView,
) -> FilteredFiles {
    let (mut filter, mut complete) = IgnoreFilter::from_settings(settings);
    complete &= platform.supported();
    if !platform.supported() {
        tracing::warn!(
            platform = %platform,
            file_count = files.len(),
            "no ignore filtering is implemented for this platform; every changed file is sent to the model"
        );
        return FilteredFiles {
            files: files.to_vec(),
            complete,
        };
    }
    if filter.is_empty() {
        // Python only filters inside `for r in compiled_patterns`, so no rule means no change.
        return FilteredFiles {
            files: files.to_vec(),
            complete,
        };
    }
    let mut kept = Vec::with_capacity(files.len());
    for file in files {
        let Some(path) = platform.path(file) else {
            continue;
        };
        if !filter.matches(&path) {
            kept.push(file.clone());
        }
    }
    if filter.timed_out() {
        complete = false;
    }
    FilteredFiles { files: kept, complete }
}

/// Filter a changed-file list, discarding the completeness flag.
#[must_use]
pub fn filter_ignored(
    files: &[FilePatchInfo],
    platform: &FilterPlatform,
    settings: &dyn SettingsView,
) -> Vec<FilePatchInfo> {
    filter_ignored_with_status(files, platform, settings).files
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::settings_from;
    use pragent_core::EditType;
    use serde_json::json;

    fn file(name: &str) -> FilePatchInfo {
        FilePatchInfo::new(name, "", EditType::Modified)
    }

    fn matches(pattern: &str, path: &str) -> bool {
        Regex::new(&translate_glob(pattern)).unwrap().is_match(path)
    }

    #[test]
    fn globs_translate_with_fnmatch_semantics() {
        assert!(matches("*.py", "src/main.py"));
        assert!(matches("*.py", "main.py"));
        assert!(!matches("*.py", "main.rs"));
        // fnmatch's `*` also matches a directory separator.
        assert!(matches("src/*.py", "src/a/b.py"));
        assert!(matches("a?c", "abc"));
        assert!(!matches("a?c", "ac"));
        assert!(matches("[ab]x", "ax"));
        assert!(matches("[ab]x", "bx"));
        assert!(!matches("[ab]x", "cx"));
        assert!(!matches("[!ab]x", "ax"));
        assert!(matches("[!ab]x", "cx"));
        assert!(matches("a+b(c)", "a+b(c)"));
        assert!(!matches("aab(c)", "a+b(c)"));
        // An unterminated class is a literal bracket.
        assert!(matches("[abc", "[abc"));
        assert!(matches("a[]b", "a[]b"));
    }

    #[test]
    fn an_impossible_range_matches_nothing() {
        assert!(!matches("[z-a]x", "zx"));
        assert!(!matches("[z-a]x", "ax"));
        assert!(!matches("[z-a]x", "x"));
    }

    #[test]
    fn split_glob_patterns_honours_brackets() {
        assert_eq!(split_glob_patterns("[*.py,*.rs]"), ["*.py", "*.rs"]);
        assert_eq!(split_glob_patterns("[ab,cd]x,*.md"), ["[ab,cd]x", "*.md"]);
        assert_eq!(split_glob_patterns("  *.py , *.rs "), ["*.py", "*.rs"]);
        assert!(split_glob_patterns("").is_empty());
    }

    #[test]
    fn globstars_are_found_outside_bracket_expressions() {
        let characters: Vec<char> = "**/src/**/x.py".chars().collect();
        assert_eq!(globstar_offsets(&characters), [0, 7]);
        let bracket: Vec<char> = "[**]/x".chars().collect();
        assert!(globstar_offsets(&bracket).is_empty());
    }

    #[test]
    fn glob_variants_cover_the_root_level_form() {
        let (regexes, complete) = translate_globs_to_regexes(&[json!("**/vendor/*.js")]);
        assert!(complete);
        assert!(
            regexes
                .iter()
                .any(|regex| Regex::new(regex).unwrap().is_match("vendor/a.js"))
        );
        assert!(
            regexes
                .iter()
                .any(|regex| Regex::new(regex).unwrap().is_match("app/vendor/a.js"))
        );
    }

    #[test]
    fn a_too_long_glob_is_skipped_and_reported() {
        let long = format!("*.{}", "x".repeat(FilterCaps::MAX_GLOB_LENGTH));
        let (regexes, complete) = translate_globs_to_regexes(&[json!(long)]);
        assert!(regexes.is_empty());
        assert!(!complete);
    }

    #[test]
    fn user_patterns_are_capped_before_compiling() {
        let long = "a".repeat(FilterCaps::USER_REGEX_MAX_LENGTH + 1);
        assert!(matches!(
            compile_user_regex(&long),
            Err(UserPatternError::TooLong { .. })
        ));
        assert!(matches!(
            compile_user_regex("(?:a{9999}){9999}"),
            Err(UserPatternError::TooRepetitive { .. })
        ));
        assert!(matches!(
            compile_user_regex("(unclosed"),
            Err(UserPatternError::Invalid(_))
        ));
        assert!(compile_user_regex("^src/.*\\.rs$").is_ok());
    }

    #[test]
    fn an_expired_budget_treats_every_user_pattern_as_no_match() {
        let mut budget = UserRegexBudget::with_budget(Duration::ZERO);
        let regex = Regex::new(".*").unwrap();
        assert!(!budget.run_match(&regex, "anything"));
        assert!(budget.timed_out());
    }

    #[test]
    fn a_fresh_budget_uses_the_pattern() {
        let mut budget = UserRegexBudget::with_budget(FilterCaps::USER_REGEX_BUDGET);
        let regex = Regex::new("^skip/").unwrap();
        assert!(budget.run_match(&regex, "skip/a.rs"));
        assert!(!budget.run_match(&regex, "src/a.rs"));
        assert!(!budget.timed_out());
    }

    #[test]
    fn user_patterns_and_globs_both_filter() {
        let settings = settings_from(json!({
            "ignore": {"regex": ["^skip/"], "glob": ["**/*.gen.rs"]},
            "config": {"ignore_language_framework": []},
        }));
        let files = vec![file("skip/a.rs"), file("src/b.gen.rs"), file("src/c.rs")];
        let filtered = filter_ignored_with_status(&files, &FilterPlatform::Github, &settings);
        assert_eq!(
            filtered
                .files
                .iter()
                .map(|file| file.filename.as_str())
                .collect::<Vec<_>>(),
            ["src/c.rs"]
        );
        assert!(filtered.complete);
    }

    #[test]
    fn generated_code_globs_are_applied() {
        let settings = settings_from(json!({
            "ignore": {"regex": [], "glob": []},
            "config": {"ignore_language_framework": ["protobuf"]},
            "generated_code": {"protobuf": ["*.pb.rs"]},
        }));
        let files = vec![file("api.pb.rs"), file("api.rs")];
        let filtered = filter_ignored_with_status(&files, &FilterPlatform::Github, &settings);
        assert_eq!(filtered.files.len(), 1);
        assert_eq!(filtered.files[0].filename, "api.rs");
        assert!(filtered.complete);
    }

    #[test]
    fn platform_paths_follow_python() {
        let path = file("src/a.rs");
        assert_eq!(FilterPlatform::Github.path(&path).as_deref(), Some("src/a.rs"));
        assert_eq!(
            FilterPlatform::Azure.path(&file("/src/a.rs")).as_deref(),
            Some("src/a.rs")
        );
        assert_eq!(FilterPlatform::Github.path(&file("")), None);
        assert_eq!(FilterPlatform::Gitea.path(&file("")).as_deref(), Some(""));
        let mut renamed = file("");
        renamed.old_filename = Some("old.rs".to_owned());
        assert_eq!(FilterPlatform::Gitlab.path(&renamed).as_deref(), Some("old.rs"));
    }

    #[test]
    fn an_unknown_platform_keeps_every_file_and_reports_incomplete() {
        let files = vec![file("a.rs")];
        let settings = settings_from(json!({}));
        let filtered = filter_ignored_with_status(&files, &FilterPlatform::Other("gerritish".to_owned()), &settings);
        assert_eq!(filtered.files, files);
        assert!(!filtered.complete);
    }

    #[test]
    fn a_bad_pattern_makes_the_pass_incomplete() {
        let settings = settings_from(json!({
            "ignore": {"regex": ["(unclosed"], "glob": []},
            "config": {"ignore_language_framework": []},
        }));
        let files = vec![file("a.rs")];
        let filtered = filter_ignored_with_status(&files, &FilterPlatform::Github, &settings);
        assert_eq!(filtered.files.len(), 1);
        assert!(!filtered.complete);
    }
}
