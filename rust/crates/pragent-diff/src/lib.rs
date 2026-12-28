//! Unified-diff parsing, patch compression and ignore filtering.
//!
//! Ports `pr_agent/algo/git_patch_processing.py`, `pr_agent/git_providers/diff_parsing.py`,
//! `pr_agent/mosaico/diff_provider.py` (the supplied-diff parser), `pr_agent/algo/file_filter.py`,
//! `pr_agent/algo/language_handler.py` and the provider-independent half of
//! `pr_agent/algo/unchanged_diff.py`.
//!
//! The unit of exchange is [`pragent_core::FilePatchInfo`]: a provider fills in `patch` and
//! `filename`, [`patch`] rewrites the hunks, [`render`] turns them into prompt text, and the
//! command layer spends that text. Every function here is deterministic and offline; nothing
//! shells out to `git` and nothing reads the environment.
//!
//! Shared data is never forked: the language and extension tables are read from
//! `pr_agent/settings/language_extensions.toml`, embedded at compile time through
//! [`LANGUAGE_EXTENSIONS_TOML`] so the binary keeps working without the Python tree.
//!
//! # Semantics that must stay byte-identical to Python
//!
//! Hunk headers (`@@ -a,b +c,d @@ section`), the per-hunk line numbering in
//! [`decouple_and_convert_to_hunks_with_lines_numbers`], the `-1` sentinels on
//! [`pragent_core::FilePatchInfo`] counters that were not computed, the `## File: 'path'`
//! header's filename quoting, and the text of the notice in [`unreadable_file_notice`].
//!
//! # Where Python needs a setting
//!
//! Functions that Python reads settings inside take the resolved values instead: [`ExtendOptions`]
//! (patch extension), [`BadExtensions`] and [`LanguageExtensions`] (language filtering) and a
//! `&dyn SettingsView` (ignore rules). `pragent-config` owns resolution; this crate never reads
//! the environment.

#![cfg_attr(test, allow(clippy::unwrap_used))]

pub mod filter;
pub mod language;
pub mod patch;
pub mod provider;
pub mod render;
pub mod settings;
pub mod unchanged;

#[cfg(test)]
pub(crate) mod test_support;

pub use filter::{
    FilterCaps, FilterPlatform, FilteredFiles, IgnoreFilter, UserPatternError, UserRegexBudget, compile_user_regex,
    filter_ignored, filter_ignored_with_status, split_glob_patterns, translate_glob, translate_globs_to_regexes,
};
pub use language::{
    AUTO_GENERATED_FILES_EXACT, BadExtensions, LANGUAGE_EXTENSIONS_TOML, LanguageExtensions, LanguageFileMatcher,
    LanguageGroup, filter_files_by_extensions, is_valid_file, numeric_languages, partition_files_by_language_filter,
    sort_files_by_main_languages,
};
pub use patch::{
    ExtendOptions, HunkHeader, NO_NEWLINE_AT_EOF_MARKER, count_patch_lines, decode_content_if_bytes, extend_patch,
    handle_patch_deletions, omit_deletion_hunks, parse_hunk_header, process_patch_lines, quote_diff_filename,
    should_skip_patch, split_diff_lines, to_hunk_only_patch,
};
pub use provider::{
    normalize_metadata_line_endings, parse_supplied_diff, parse_unified_diff, reconstruct_base_file_checked,
    strip_diff_path_prefix, unquote_git_path,
};
pub use render::{
    HunkSelection, decouple_and_convert_to_hunks_with_lines_numbers, extract_hunk_lines_from_patch,
    unreadable_file_notice,
};
pub use unchanged::{
    RunState, SkipReason, UNCHANGED_DIFF_IDENTITY, commit_patch_fingerprint, diff_fingerprint,
    format_unchanged_diff_marker, parse_unchanged_diff_comment, quote_percent, render_unchanged_diff_comment,
    skip_reason, unquote_percent,
};
