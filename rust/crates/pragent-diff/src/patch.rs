//! Hunk headers, patch splitting, context extension and deletion-only hunk removal.
//!
//! Port of `pr_agent/algo/git_patch_processing.py`. Everything here works on a single file's
//! patch, in the shape a provider hands it over: hunk-only or with `---`/`+++` file metadata,
//! LF-delimited as git writes it.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::LazyLock;

use pragent_core::{EditType, ports::SettingsView};
use regex::Regex;

use crate::settings::{normalize_setting_strings, python_strip};

/// The line git emits after a hunk whose last line has no newline; consumers skip it.
pub const NO_NEWLINE_AT_EOF_MARKER: &str = r"\ No newline at end of file";

/// The characters `str.splitlines()` breaks on, which git's LF-delimited format does not.
const SPLITLINES_BREAK_CHARS: [char; 10] = [
    '\n', '\r', '\u{b}', '\u{c}', '\u{1c}', '\u{1d}', '\u{1e}', '\u{85}', '\u{2028}', '\u{2029}',
];

/// `RE_HUNK_HEADER`: the counters can be omitted (`@@ -1 +1 @@`) and the section header is
/// optional. One pattern, compiled once; no nested or adjacent unbounded quantifiers.
static RE_HUNK_HEADER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@ ?(.*)")
        .expect("the hunk header pattern is a fixed literal")
});

/// A parsed unified-diff hunk header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HunkHeader {
    /// Text after the closing `@@`, which names the enclosing function or section.
    pub section_header: String,
    /// First base-side line, 1-based.
    pub start1: i64,
    /// Base-side line count; 1 when the header omits it.
    pub size1: i64,
    /// First head-side line, 1-based.
    pub start2: i64,
    /// Head-side line count; 1 when the header omits it.
    pub size2: i64,
}

/// Parse one hunk header line, or return `None` when the line is not a hunk header.
///
/// This is the public form of Python's `extract_hunk_headers`, which takes a regex match; the
/// counters default exactly as Python's helper defaults them (`start` to 0, `size` to 1).
#[must_use]
pub fn parse_hunk_header(line: &str) -> Option<HunkHeader> {
    let captures = RE_HUNK_HEADER.captures(line)?;
    Some(extract_hunk_headers(&captures))
}

fn counter(captures: &regex::Captures<'_>, group: usize, default: i64) -> i64 {
    captures
        .get(group)
        .and_then(|value| value.as_str().parse::<i64>().ok())
        .unwrap_or(default)
}

/// Python's `extract_hunk_headers`: `group(1)`/`group(3)` are the starts, `group(2)`/`group(4)`
/// the sizes, `group(5)` the section header.
fn extract_hunk_headers(captures: &regex::Captures<'_>) -> HunkHeader {
    HunkHeader {
        section_header: captures
            .get(5)
            .map_or_else(String::new, |value| value.as_str().to_owned()),
        start1: counter(captures, 1, 0),
        size1: counter(captures, 2, 1),
        start2: counter(captures, 3, 0),
        size2: counter(captures, 4, 1),
    }
}

/// Split diff text on line feeds only, as git does.
///
/// `str.splitlines()` also breaks on U+2028 and form feeds, which would split a hunk line that
/// merely contains one. A trailing line feed does not produce a final empty line, and one
/// carriage return is dropped from each line so CRLF diffs compare equal to LF diffs.
#[must_use]
pub fn split_diff_lines(text: &str) -> Vec<&str> {
    let mut lines: Vec<&str> = text.split('\n').collect();
    if lines.last() == Some(&"") {
        lines.pop();
    }
    lines
        .into_iter()
        .map(|line| line.strip_suffix('\r').unwrap_or(line))
        .collect()
}

/// Render a path the way PR-Agent shows it in a `## File:` header.
///
/// A printable path is quoted with single quotes and otherwise left alone, including any quote
/// or backslash it contains. A path with a non-printable character is rendered as a JSON string
/// so the header stays one line.
#[must_use]
pub fn quote_diff_filename(filename: &str) -> String {
    if filename.chars().all(is_printable) {
        return format!("'{filename}'");
    }
    // `json.dumps(filename, ensure_ascii=False)` first: this escapes quotes, backslashes and
    // the C0 controls, and leaves every other character as it is.
    let encoded = serde_json::to_string(filename).unwrap_or_else(|_| format!("{filename:?}"));
    // The surrounding quotes are kept: Python quotes a non-printable name as `"a\tb"`.
    let mut out = String::with_capacity(encoded.len());
    for character in encoded.chars() {
        if is_printable(character) {
            out.push(character);
        } else {
            push_json_escaped(&mut out, character);
        }
    }
    out
}

/// `str.isprintable()` for one character.
///
/// Unicode's general categories decide this in Python: controls (Cc), formats (Cf), the line
/// and paragraph separators (Zl, Zp), other separators (Zs) and private use (Co) are not
/// printable. Unassigned code points (Cn) are not modelled, because that needs a Unicode
/// version table the port does not carry.
fn is_printable(character: char) -> bool {
    if character == ' ' {
        return true;
    }
    if character.is_control() || character.is_whitespace() {
        return false;
    }
    if is_format(character) || is_private_use(character) {
        return false;
    }
    true
}

/// Unicode general category Cf for the ranges a path can realistically hold.
fn is_format(character: char) -> bool {
    matches!(character,
        '\u{00ad}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061c}'
            | '\u{06dd}'
            | '\u{070f}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08e2}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206f}'
            | '\u{feff}'
            | '\u{fff9}'..='\u{fffb}'
            | '\u{110bd}'
            | '\u{110cd}'
            | '\u{13430}'..='\u{1343f}'
            | '\u{1bca0}'..='\u{1bca3}'
            | '\u{1d173}'..='\u{1d17a}'
            | '\u{e0001}'
            | '\u{e0020}'..='\u{e007f}')
}

/// Unicode general category Co.
fn is_private_use(character: char) -> bool {
    matches!(character,
        '\u{e000}'..='\u{f8ff}' | '\u{f0000}'..='\u{ffffd}' | '\u{100000}'..='\u{10fffd}')
}

/// `json.dumps(character)[1:-1]` with `ensure_ascii`, which is always `\uXXXX` and a surrogate
/// pair above the basic plane.
fn push_json_escaped(out: &mut String, character: char) {
    let code = u32::from(character);
    if code <= 0xffff {
        out.push_str(&format!("\\u{code:04x}"));
    } else {
        let adjusted = code - 0x1_0000;
        let high = 0xd800 + (adjusted >> 10);
        let low = 0xdc00 + (adjusted & 0x3ff);
        out.push_str(&format!("\\u{high:04x}\\u{low:04x}"));
    }
}

/// Count added and removed lines using git's LF-delimited patch lines, as Python's
/// `count_patch_lines` does: the leading character of a patch counts too.
#[must_use]
pub fn count_patch_lines(patch: &str) -> (i64, i64) {
    let plus = patch.matches("\n+").count() as i64 + i64::from(patch.starts_with('+'));
    let minus = patch.matches("\n-").count() as i64 + i64::from(patch.starts_with('-'));
    (plus, minus)
}

/// Drop the file metadata before the first hunk, because `FilePatchInfo::patch` consumers
/// treat `---`/`+++` headers as changed source lines.
///
/// Returns an empty string when the file has no textual hunk, for example a rename-only change.
#[must_use]
pub fn to_hunk_only_patch(patch_str: &str) -> &str {
    let mut from = 0;
    while let Some(offset) = patch_str[from..].find("@@") {
        let index = from + offset;
        let starts_line = index == 0
            || patch_str[..index]
                .chars()
                .next_back()
                .is_some_and(|previous| SPLITLINES_BREAK_CHARS.contains(&previous));
        if starts_line {
            return &patch_str[index..];
        }
        from = index + 2;
    }
    ""
}

/// Configuration that shapes patch extension, mirroring the keys `pr_processing.py` reads.
///
/// [`ExtendOptions::default`] is the default of the Python `extend_patch` signature, which
/// extends nothing; [`ExtendOptions::from_settings`] reads the configured values instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtendOptions {
    /// Extra context lines before each hunk (`config.patch_extra_lines_before`).
    pub extra_lines_before: i64,
    /// Extra context lines after each hunk (`config.patch_extra_lines_after`).
    pub extra_lines_after: i64,
    /// Whether the section header may move the context window (`config.allow_dynamic_context`).
    pub allow_dynamic_context: bool,
    /// Upper bound for the dynamic window (`config.max_extra_lines_before_dynamic_context`).
    pub max_extra_lines_before_dynamic_context: i64,
    /// File extensions whose patch is never extended (`config.patch_extension_skip_types`).
    pub skip_extension_types: Vec<String>,
}

impl Default for ExtendOptions {
    fn default() -> Self {
        Self {
            extra_lines_before: 0,
            extra_lines_after: 0,
            allow_dynamic_context: true,
            max_extra_lines_before_dynamic_context: 10,
            skip_extension_types: Vec::new(),
        }
    }
}

impl ExtendOptions {
    /// Read the extension settings from a resolved settings snapshot.
    #[must_use]
    pub fn from_settings(settings: &dyn SettingsView) -> Self {
        Self {
            extra_lines_before: settings.get_i64("config.patch_extra_lines_before").unwrap_or(0),
            extra_lines_after: settings.get_i64("config.patch_extra_lines_after").unwrap_or(0),
            allow_dynamic_context: settings.get_bool_or("config.allow_dynamic_context", true),
            max_extra_lines_before_dynamic_context: settings
                .get_i64("config.max_extra_lines_before_dynamic_context")
                .unwrap_or(10),
            skip_extension_types: normalize_setting_strings(settings.raw("config.patch_extension_skip_types"), false),
        }
    }
}

/// `should_skip_patch`: a filename whose extension is configured to be skipped keeps its raw
/// patch, because documentation and text files are reviewed from the full file instead.
#[must_use]
pub fn should_skip_patch(filename: &str, skip_extension_types: &[String]) -> bool {
    if skip_extension_types.is_empty() || filename.is_empty() {
        return false;
    }
    let lowered = filename.to_lowercase();
    skip_extension_types
        .iter()
        .any(|skip_type| lowered.ends_with(&skip_type.to_lowercase()))
}

/// Decode file content the way Python's `decode_if_bytes` does: a UTF-16 BOM selects UTF-16,
/// valid UTF-8 stays as it is, and any other byte sequence is read as latin-1, which cannot
/// fail and preserves every byte.
///
/// Python falls through to latin-1 when UTF-16 decoding raises. An unpaired UTF-16 surrogate is
/// the one divergence: it becomes U+FFFD here instead of falling back.
#[must_use]
pub fn decode_content_if_bytes(content: &[u8]) -> Cow<'_, str> {
    if content.starts_with(&[0xff, 0xfe]) || content.starts_with(&[0xfe, 0xff]) {
        let little_endian = content[0] == 0xff;
        let units: Vec<u16> = content[2..]
            .chunks_exact(2)
            .map(|pair| {
                if little_endian {
                    u16::from_le_bytes([pair[0], pair[1]])
                } else {
                    u16::from_be_bytes([pair[0], pair[1]])
                }
            })
            .collect();
        if content[2..].len() == units.len() * 2 {
            return Cow::Owned(String::from_utf16_lossy(&units));
        }
    }
    match std::str::from_utf8(content) {
        Ok(text) => Cow::Borrowed(text),
        Err(_) => Cow::Owned(content.iter().map(|byte| char::from(*byte)).collect()),
    }
}

/// Extend each hunk with extra lines of context, so a model sees the enclosing function.
///
/// Returns `patch_str` unchanged when there is nothing to extend with: no patch, no original
/// file content, no extra lines requested, or a file whose extension is skipped. Python also
/// returns the patch when extension raises; the port cannot fail, so a hunk that does not line
/// up with the original file is simply left as it is.
#[must_use]
pub fn extend_patch(
    original_file_str: &str,
    patch_str: &str,
    patch_extra_lines_before: i64,
    patch_extra_lines_after: i64,
    filename: &str,
    new_file_str: &str,
    options: &ExtendOptions,
) -> String {
    if patch_str.is_empty()
        || (patch_extra_lines_before == 0 && patch_extra_lines_after == 0)
        || original_file_str.is_empty()
    {
        return patch_str.to_owned();
    }
    if should_skip_patch(filename, &options.skip_extension_types) {
        return patch_str.to_owned();
    }
    process_patch_lines(
        patch_str,
        original_file_str,
        patch_extra_lines_before,
        patch_extra_lines_after,
        new_file_str,
        options,
    )
}

/// The hunk window being built, so the three places that recompute it agree.
struct HunkWindow {
    start1: i64,
    size1: i64,
    start2: i64,
    size2: i64,
    extra_lines_after: i64,
    last_extended_old_line: i64,
}

impl HunkWindow {
    /// Python's `_calc_context_limits`: grow the window by `lines_before` and by the extra
    /// lines after the hunk, but never past the end of the original file.
    fn limits(&self, patch_lines_before: i64, len_original_lines: i64) -> (i64, i64, i64, i64) {
        let lines_before = patch_lines_before
            .min(self.start1 - 1)
            .min(self.start2 - 1)
            .min(self.start1 - self.last_extended_old_line - 1)
            .max(0);
        let extended_start1 = self.start1 - lines_before;
        let mut extended_size1 = self.size1 + lines_before + self.extra_lines_after;
        let extended_start2 = self.start2 - lines_before;
        let mut extended_size2 = self.size2 + lines_before + self.extra_lines_after;
        if extended_start1 - 1 + extended_size1 > len_original_lines {
            // We cannot extend beyond the original file.
            let delta_cap = extended_start1 - 1 + extended_size1 - len_original_lines;
            extended_size1 = (extended_size1 - delta_cap).max(self.size1);
            extended_size2 = (extended_size2 - delta_cap).max(self.size2);
        }
        (extended_start1, extended_size1, extended_start2, extended_size2)
    }
}

/// Rewrite every hunk header so it covers the extended window, and insert the context lines.
///
/// This is Python's `process_patch_lines`; see [`extend_patch`] for the entry point.
#[must_use]
pub fn process_patch_lines(
    patch_str: &str,
    original_file_str: &str,
    patch_extra_lines_before: i64,
    patch_extra_lines_after: i64,
    new_file_str: &str,
    options: &ExtendOptions,
) -> String {
    let file_original_lines = split_diff_lines(original_file_str);
    let len_original_lines = file_original_lines.len() as i64;
    let patch_lines = split_diff_lines(patch_str);
    // Head lines are only consulted before each hunk, never after it.
    // Zero-length head hunks point to the line preceding an insertion or deletion.
    let head_prefix_lines = patch_lines
        .iter()
        .filter_map(|line| parse_hunk_header(line))
        .map(|header| ((header.start2 - 1) + i64::from(header.size2 == 0)).max(0))
        .max()
        .unwrap_or(0);
    let mut file_new_lines: Vec<&str> = Vec::new();
    if !new_file_str.is_empty() && head_prefix_lines > 0 {
        let mut end = 0;
        for _ in 0..head_prefix_lines {
            match new_file_str[end..].find('\n') {
                Some(offset) => end += offset + 1,
                None => {
                    end = new_file_str.len();
                    break;
                }
            }
        }
        file_new_lines = split_diff_lines(&new_file_str[..end]);
    }

    let mut extended_patch_lines: Vec<String> = Vec::new();
    let hunk_starts: Vec<(usize, i64)> = patch_lines
        .iter()
        .enumerate()
        .filter_map(|(index, line)| parse_hunk_header(line).map(|header| (index, header.start1)))
        .collect();
    let mut next_hunk_start: HashMap<usize, i64> = HashMap::new();
    for pair in hunk_starts.windows(2) {
        next_hunk_start.insert(pair[0].0, pair[1].1);
    }

    let mut is_valid_hunk = true;
    let mut window = HunkWindow {
        start1: -1,
        size1: -1,
        start2: -1,
        size2: -1,
        extra_lines_after: 0,
        last_extended_old_line: 0,
    };

    for (index, line) in patch_lines.iter().enumerate() {
        if line.starts_with("@@")
            && let Some(header) = parse_hunk_header(line)
        {
            // Finish processing the previous hunk before starting this one.
            if is_valid_hunk && window.start1 != -1 && window.extra_lines_after > 0 {
                let extra = py_slice(
                    &file_original_lines,
                    window.start1 + window.size1 - 1,
                    window.start1 + window.size1 - 1 + window.extra_lines_after,
                );
                extended_patch_lines.extend(extra.iter().map(|line| format!(" {line}")));
            }

            let mut section_header = header.section_header;
            window.size1 = header.size1;
            window.size2 = header.size2;
            window.start1 = header.start1;
            window.start2 = header.start2;
            let header_start1 = window.start1;
            let header_start2 = window.start2;
            // Shift a zero-length side (a pure insertion or deletion, as in `git diff -U0`) by
            // one line: its header numbers the line *before* the change.
            if window.size1 == 0 {
                window.start1 += 1;
            }
            if window.size2 == 0 {
                window.start2 += 1;
            }
            window.extra_lines_after = patch_extra_lines_after.min(
                (next_hunk_start.get(&index).copied().unwrap_or(len_original_lines + 1) - window.start1 - window.size1)
                    .max(0),
            );

            is_valid_hunk =
                check_if_hunk_lines_matches_to_file(index, &file_original_lines, &patch_lines, window.start1);

            let mut delta_lines_original: Vec<String> = Vec::new();
            let mut extended_start1;
            let mut extended_size1;
            let mut extended_start2;
            let mut extended_size2;
            if is_valid_hunk && (patch_extra_lines_before > 0 || patch_extra_lines_after > 0) {
                if options.allow_dynamic_context
                    && !file_new_lines.is_empty()
                    && !python_strip(&section_header).is_empty()
                {
                    let (mut start1, mut size1, mut start2, mut size2) =
                        window.limits(options.max_extra_lines_before_dynamic_context, len_original_lines);
                    let lines_before_original = py_slice(&file_original_lines, start1 - 1, window.start1 - 1);
                    let lines_before_new = py_slice(&file_new_lines, start2 - 1, window.start2 - 1);
                    let mut found_header = false;
                    for (offset, candidate) in lines_before_original.iter().enumerate() {
                        if candidate.contains(section_header.as_str()) {
                            let offset = offset as i64;
                            start1 += offset;
                            start2 += offset;
                            size1 -= offset;
                            size2 -= offset;
                            let original_context = py_slice(lines_before_original, offset, i64::MAX);
                            let new_context = py_slice(lines_before_new, offset, i64::MAX);
                            // Dynamic context only applies when both sides agree on the lines.
                            if original_context == new_context {
                                found_header = true;
                                section_header = String::new();
                            }
                            break;
                        }
                    }
                    if !found_header {
                        (start1, size1, start2, size2) = window.limits(patch_extra_lines_before, len_original_lines);
                    }
                    extended_start1 = start1;
                    extended_size1 = size1;
                    extended_start2 = start2;
                    extended_size2 = size2;
                } else {
                    (extended_start1, extended_size1, extended_start2, extended_size2) =
                        window.limits(patch_extra_lines_before, len_original_lines);
                }

                // The extra lines before the hunk can differ between the two sides when lines
                // were inserted above the hunk; then only the common tail is safe context.
                delta_lines_original = py_slice(&file_original_lines, extended_start1 - 1, window.start1 - 1)
                    .iter()
                    .map(|line| format!(" {line}"))
                    .collect();
                if !file_new_lines.is_empty() {
                    let delta_lines_new: Vec<String> =
                        py_slice(&file_new_lines, extended_start2 - 1, window.start2 - 1)
                            .iter()
                            .map(|line| format!(" {line}"))
                            .collect();
                    if delta_lines_original != delta_lines_new {
                        let mut found_mini_match = false;
                        for offset in 0..delta_lines_original.len() {
                            let original_tail = py_slice(&delta_lines_original, offset as i64, i64::MAX);
                            let new_tail = py_slice(&delta_lines_new, offset as i64, i64::MAX);
                            if original_tail == new_tail {
                                let offset = offset as i64;
                                delta_lines_original = original_tail.to_vec();
                                extended_start1 += offset;
                                extended_size1 -= offset;
                                extended_start2 += offset;
                                extended_size2 -= offset;
                                found_mini_match = true;
                                break;
                            }
                        }
                        if !found_mini_match {
                            (extended_start1, extended_size1, extended_start2, extended_size2) =
                                window.limits(0, len_original_lines);
                            delta_lines_original.clear();
                        }
                    }
                }

                // Drop the section header when it already appears in the added context lines.
                if !section_header.is_empty()
                    && !options.allow_dynamic_context
                    && delta_lines_original
                        .iter()
                        .any(|line| line.contains(section_header.as_str()))
                {
                    section_header = String::new();
                }
            } else {
                extended_start1 = window.start1;
                extended_size1 = window.size1;
                extended_start2 = window.start2;
                extended_size2 = window.size2;
            }
            // Keep the original header numbering for a hunk that is still zero-length.
            if extended_size1 == 0 {
                extended_start1 = header_start1;
            }
            if extended_size2 == 0 {
                extended_start2 = header_start2;
            }
            extended_patch_lines.push(String::new());
            extended_patch_lines.push(format!(
                "@@ -{extended_start1},{extended_size1} +{extended_start2},{extended_size2} @@ {section_header}"
            ));
            extended_patch_lines.extend(delta_lines_original);
            window.last_extended_old_line = extended_start1 + extended_size1 - 1;
            continue;
        }
        extended_patch_lines.push((*line).to_owned());
    }

    // Finish processing the last hunk.
    if window.start1 != -1 && window.extra_lines_after > 0 && is_valid_hunk {
        let extra = py_slice(
            &file_original_lines,
            window.start1 + window.size1 - 1,
            window.start1 + window.size1 - 1 + window.extra_lines_after,
        );
        extended_patch_lines.extend(extra.iter().map(|line| format!(" {line}")));
    }

    extended_patch_lines.join("\n")
}

/// Check whether the first payload line of a hunk matches the original file.
///
/// A hunk whose header does not line up with the file cannot be extended: inserting context
/// lines would move the changed lines. Python additionally probes a few legacy encodings and
/// still declines to extend when one of them matches, so the outcome here is the same.
fn check_if_hunk_lines_matches_to_file(
    index: usize,
    original_lines: &[&str],
    patch_lines: &[&str],
    start1: i64,
) -> bool {
    let Some(next) = patch_lines.get(index + 1) else {
        return true;
    };
    // An empty payload line makes Python's `patch_lines[i + 1][0]` raise, which marks the hunk
    // invalid; keep that outcome instead of extending a hunk the check could not read.
    let Some(first) = next.chars().next() else {
        return false;
    };
    if first != ' ' {
        return true;
    }
    match py_index(original_lines, start1 - 1) {
        Some(original) => python_strip(original) == python_strip(next),
        // Python's index lookup raises here, which also marks the hunk invalid.
        None => false,
    }
}

/// Python list slicing: negative indexes count from the end and both bounds are clamped.
fn py_slice<T>(items: &[T], start: i64, stop: i64) -> &[T] {
    let len = items.len() as i64;
    let normalize = |index: i64| -> i64 {
        let index = if index < 0 { index + len } else { index };
        index.clamp(0, len)
    };
    let start = normalize(start);
    let stop = normalize(stop).max(start);
    &items[start as usize..stop as usize]
}

/// Python list indexing, where a negative index counts from the end.
fn py_index<T>(items: &[T], index: i64) -> Option<&T> {
    let len = items.len() as i64;
    let index = if index < 0 { index + len } else { index };
    usize::try_from(index).ok().and_then(|index| items.get(index))
}

/// Remove hunks that only delete lines, keeping any hunk that adds something.
///
/// Used after whole-file deletion handling so a review does not spend its budget on removed
/// code. Python's `omit_deletion_hunks` takes the split lines and returns the joined result.
#[must_use]
pub fn omit_deletion_hunks(patch_lines: &[&str]) -> String {
    let mut temp_hunk: Vec<&str> = Vec::new();
    let mut added_patch: Vec<&str> = Vec::new();
    let mut add_hunk = false;
    let mut inside_hunk = false;

    for line in patch_lines {
        if line.starts_with("@@") {
            if parse_hunk_header(line).is_some() {
                // A deletion-only hunk must not leak into the next hunk's output.
                if inside_hunk {
                    if add_hunk {
                        added_patch.extend(temp_hunk.iter().copied());
                    }
                    temp_hunk.clear();
                    add_hunk = false;
                }
                temp_hunk.push(line);
                inside_hunk = true;
            }
        } else {
            temp_hunk.push(line);
            if line.starts_with('+') {
                add_hunk = true;
            }
        }
    }
    if inside_hunk && add_hunk {
        added_patch.extend(temp_hunk.iter().copied());
    }
    added_patch.join("\n")
}

/// Handle an entire-file deletion or a patch whose hunks are all deletions.
///
/// `None` means "the file was deleted, do not show a patch"; Python signals that with `None`
/// from `handle_patch_deletions`. Otherwise the patch with its deletion-only hunks removed is
/// returned, or the input patch when nothing was removed.
#[must_use]
pub fn handle_patch_deletions(
    patch: &str,
    _original_file_content_str: &str,
    new_file_content_str: &str,
    file_name: &str,
    edit_type: EditType,
) -> Option<String> {
    if new_file_content_str.is_empty() && matches!(edit_type, EditType::Deleted | EditType::Unknown) {
        // A deleted file is reported by name; its patch would only be removed lines.
        tracing::debug!(file = file_name, "minimizing deleted file");
        return None;
    }
    // `---`/`+++` file headers would count as an added line and keep every deletion hunk.
    let patch_lines = split_diff_lines(to_hunk_only_patch(patch));
    let patch_new = omit_deletion_hunks(&patch_lines);
    let patch_new = if patch_new.is_empty() {
        patch_lines.join("\n")
    } else {
        patch_new
    };
    if !patch_new.is_empty() && patch != patch_new {
        tracing::debug!(file = file_name, "hunks were deleted");
        return Some(patch_new);
    }
    Some(patch.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(line: &str) -> HunkHeader {
        parse_hunk_header(line).expect("a hunk header")
    }

    #[test]
    fn split_diff_lines_breaks_on_lf_only() {
        assert_eq!(split_diff_lines("a\nb\n"), ["a", "b"]);
        assert_eq!(split_diff_lines("a\r\nb\r\n"), ["a", "b"]);
        assert_eq!(split_diff_lines("a\u{2028}b"), ["a\u{2028}b"]);
        assert_eq!(split_diff_lines(""), Vec::<&str>::new());
        assert_eq!(split_diff_lines("\n"), [""]);
    }

    #[test]
    fn quote_diff_filename_matches_python_forms() {
        assert_eq!(quote_diff_filename("src/main.rs"), "'src/main.rs'");
        assert_eq!(quote_diff_filename("with space.py"), "'with space.py'");
        assert_eq!(quote_diff_filename(r"has'quote.py"), "'has'quote.py'");
        assert_eq!(quote_diff_filename("tab\there.py"), r#""tab\there.py""#);
        assert_eq!(quote_diff_filename("del\u{7f}.py"), r#""del\u007f.py""#);
        assert_eq!(quote_diff_filename("line\u{2028}sep"), r#""line\u2028sep""#);
        assert_eq!(quote_diff_filename("emoji\u{1f600}"), "'emoji\u{1f600}'");
        assert_eq!(quote_diff_filename("bsp\u{8}.py"), r#""bsp\b.py""#);
    }

    #[test]
    fn count_patch_lines_counts_the_leading_marker() {
        assert_eq!(count_patch_lines("+one\n-two\n three"), (1, 1));
        assert_eq!(count_patch_lines("@@ -1 +1 @@\n-a\n+b"), (1, 1));
        assert_eq!(count_patch_lines(""), (0, 0));
    }

    #[test]
    fn to_hunk_only_patch_drops_metadata() {
        let patch = "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y";
        assert_eq!(to_hunk_only_patch(patch), "@@ -1 +1 @@\n-x\n+y");
        assert_eq!(to_hunk_only_patch("@@ -1 +1 @@\n-x\n+y"), "@@ -1 +1 @@\n-x\n+y");
        assert_eq!(to_hunk_only_patch("no hunk here"), "");
        assert_eq!(to_hunk_only_patch(""), "");
        // A `@@` that is not at the start of a line is not a hunk header.
        assert_eq!(to_hunk_only_patch("x@@ -1 +1 @@"), "");
    }

    #[test]
    fn hunk_header_defaults_match_python() {
        let short = header("@@ -1 +1 @@");
        assert_eq!((short.start1, short.size1, short.start2, short.size2), (1, 1, 1, 1));
        assert_eq!(short.section_header, "");
        let long = header("@@ -10,3 +20,4 @@ fn main()");
        assert_eq!((long.start1, long.size1, long.start2, long.size2), (10, 3, 20, 4));
        assert_eq!(long.section_header, "fn main()");
        let section = header("@@ -1,2 +1,2 @@my_section");
        assert_eq!(section.section_header, "my_section");
        assert!(parse_hunk_header("@@ nonsense @@").is_none());
        assert!(parse_hunk_header("diff --git a/x b/x").is_none());
    }

    #[test]
    fn omit_deletion_hunks_keeps_only_additions() {
        let patch = "@@ -1,2 +1,1 @@\n-a\n-b\n@@ -5,1 +4,2 @@\n c\n+d";
        let lines = split_diff_lines(patch);
        assert_eq!(omit_deletion_hunks(&lines), "@@ -5,1 +4,2 @@\n c\n+d");
        let only_deletions = split_diff_lines("@@ -1,1 +1,0 @@\n-a");
        assert_eq!(omit_deletion_hunks(&only_deletions), "");
    }

    #[test]
    fn handle_patch_deletions_uses_none_for_a_deleted_file() {
        assert_eq!(
            handle_patch_deletions("@@ -1 +0,0 @@\n-a", "a", "", "a.py", EditType::Deleted),
            None
        );
        assert_eq!(
            handle_patch_deletions("@@ -1 +0,0 @@\n-a", "a", "", "a.py", EditType::Unknown),
            None
        );
        // A modified file keeps its patch even when the head side is empty.
        assert_eq!(
            handle_patch_deletions("@@ -1 +1 @@\n-a\n+b", "a", "", "a.py", EditType::Modified),
            Some("@@ -1 +1 @@\n-a\n+b".to_owned())
        );
    }

    #[test]
    fn extend_patch_returns_the_patch_when_it_cannot_extend() {
        let options = ExtendOptions {
            extra_lines_before: 1,
            ..ExtendOptions::default()
        };
        assert_eq!(
            extend_patch("", "@@ -1 +1 @@", 1, 0, "a.py", "", &options),
            "@@ -1 +1 @@"
        );
        let unchanged = extend_patch("a\n", "@@ -1 +1 @@", 0, 0, "a.py", "", &options);
        assert_eq!(unchanged, "@@ -1 +1 @@");
    }

    #[test]
    fn should_skip_patch_matches_suffix_case_insensitively() {
        let skip = vec![".md".to_owned(), ".TXT".to_owned()];
        assert!(should_skip_patch("docs/guide.md", &skip));
        assert!(should_skip_patch("NOTES.txt", &skip));
        assert!(!should_skip_patch("src/main.rs", &skip));
        assert!(!should_skip_patch("guide.md", &[]));
    }

    #[test]
    fn decode_content_prefers_bom_then_utf8_then_latin1() {
        assert_eq!(decode_content_if_bytes("héllo".as_bytes()), "héllo");
        assert_eq!(decode_content_if_bytes(&[0xff, 0xfe, b'h', 0, b'i', 0]), "hi");
        assert_eq!(decode_content_if_bytes(&[0xfe, 0xff, 0, b'h', 0, b'i']), "hi");
        // 0xFF is not valid UTF-8, so the bytes are read as latin-1.
        assert_eq!(decode_content_if_bytes(&[0xff, b'a']), "\u{ff}a");
    }

    #[test]
    fn python_slicing_clamps_and_wraps() {
        let items = ["a", "b", "c"];
        assert_eq!(py_slice(&items, 0, 2), ["a", "b"]);
        assert_eq!(py_slice(&items, -1, 3), ["c"]);
        assert_eq!(py_slice(&items, 2, 1), Vec::<&str>::new());
        assert_eq!(py_slice(&items, 0, 99), items);
        assert_eq!(py_index(&items, -1), Some(&"c"));
        assert_eq!(py_index(&items, 3), None);
    }
}
