//! Splitting a git diff into per-file patches.
//!
//! Ports `pr_agent/git_providers/diff_parsing.py` ([`parse_unified_diff`],
//! [`reconstruct_base_file_checked`]) and the supplied-diff splitter from
//! `pr_agent/mosaico/diff_provider.py` ([`parse_supplied_diff`]). Both accept the text a git
//! provider or a pasted patch hands over and produce [`FilePatchInfo`] values; they differ in
//! what the provider is expected to fill in afterwards.
//!
//! The parser is line-driven, and a hunk payload is consumed by its declared line counts, so a
//! removed source line that happens to start with `--- ` or `+++ ` cannot be mistaken for a file
//! header. `\ No newline at end of file` keeps its meaning: it belongs to the line above it.

use std::sync::LazyLock;

use pragent_core::{EditType, FilePatchInfo, PragentError, Result};
use regex::Regex;

use crate::patch::{HunkHeader, count_patch_lines, parse_hunk_header, split_diff_lines, to_hunk_only_patch};

/// `diff --git a/<path> b/<path>`, where either side may be a quoted path.
///
/// The alternation is between two disjoint patterns (a quoted run and a bare run), so it cannot
/// match the same characters two ways and the engine stays linear.
static RE_DIFF_GIT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"^diff --git (?P<a>"(?:[^"\\]|\\.)*"|\S+) (?P<b>"(?:[^"\\]|\\.)*"|\S+)\s*$"#)
        .expect("the diff header pattern is a fixed literal")
});

/// The C escapes git writes inside a quoted path; every other escaped byte stands for itself.
fn c_escape(byte: u8) -> u8 {
    match byte {
        b'a' => 0x07,
        b'b' => 0x08,
        b't' => b'\t',
        b'n' => b'\n',
        b'v' => 0x0b,
        b'f' => 0x0c,
        b'r' => b'\r',
        other => other,
    }
}

/// Undo git's C-style quoting of a path (`core.quotePath`).
///
/// git escapes bytes rather than characters, so an octal escape stands for one byte of the
/// UTF-8 path; the decoded bytes are read as UTF-8 with replacement, as Python does. A path
/// that is not quoted is returned unchanged, so callers can apply this unconditionally.
#[must_use]
pub fn unquote_git_path(path: &str) -> String {
    let bytes = path.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'"' || bytes[bytes.len() - 1] != b'"' {
        return path.to_owned();
    }
    let inner = &bytes[1..bytes.len() - 1];
    let mut decoded: Vec<u8> = Vec::with_capacity(inner.len());
    let mut index = 0;
    while index < inner.len() {
        if inner[index] != b'\\' {
            decoded.push(inner[index]);
            index += 1;
            continue;
        }
        let escaped = &inner[index + 1..];
        let octal = escaped.len() >= 3 && escaped[..3].iter().all(|byte| (b'0'..=b'7').contains(byte));
        if octal {
            decoded.push((escaped[0] - b'0') * 64 + (escaped[1] - b'0') * 8 + (escaped[2] - b'0'));
            index += 4;
        } else if let Some(byte) = escaped.first() {
            decoded.push(c_escape(*byte));
            index += 2;
        } else {
            // A trailing backslash has nothing to escape.
            decoded.push(b'\\');
            index += 1;
        }
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

/// `_strip_prefix`: unquote, then drop the `a/` or `b/` side prefix.
///
/// `/dev/null` is kept as is; callers use it only to recognise an added or deleted file.
#[must_use]
pub fn strip_diff_path_prefix(path: Option<&str>) -> Option<String> {
    let path = path?;
    let path = unquote_git_path(path);
    Some(
        path.strip_prefix("a/")
            .or_else(|| path.strip_prefix("b/"))
            .unwrap_or(&path)
            .to_owned(),
    )
}

/// Normalise CRLF in the diff's metadata lines while keeping hunk payload line endings.
///
/// CR from a CRLF file header otherwise survives into the parsed path and makes a modified file
/// look like a rename. The hunk body is counted, not searched, so a payload line that starts
/// with `--- ` is left alone.
#[must_use]
pub fn normalize_metadata_line_endings(diff_text: &str) -> String {
    let mut normalized = String::with_capacity(diff_text.len());
    let mut hunk_lines_remaining = 0_i64;
    for line in split_lines_with_endings(diff_text) {
        if hunk_lines_remaining == 0 {
            match line.strip_suffix("\r\n") {
                Some(without_carriage_return) => {
                    normalized.push_str(without_carriage_return);
                    normalized.push('\n');
                }
                None => normalized.push_str(line),
            }
        } else {
            normalized.push_str(line);
        }
        if let Some(header) = parse_hunk_header(line) {
            hunk_lines_remaining = header.size1 + header.size2;
        } else if hunk_lines_remaining > 0 && !line.starts_with('\\') {
            // A context line counts toward both sides.
            hunk_lines_remaining -= if line.starts_with('+') || line.starts_with('-') {
                1
            } else {
                2
            };
        }
    }
    normalized
}

/// Split on LF and keep each line's terminator, the way `io.StringIO(text, newline="\n")`
/// iterates.
fn split_lines_with_endings(text: &str) -> Vec<&str> {
    text.split_inclusive('\n').collect()
}

/// One payload line of a hunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HunkLineKind {
    Context,
    Added,
    Removed,
    NoNewline,
    /// An empty line after the hunk's declared counts, which unidiff keeps as a separator.
    Separator,
}

#[derive(Debug, Clone, Copy)]
struct RawLine<'a> {
    kind: HunkLineKind,
    /// The line as it appears in the diff, marker included.
    raw: &'a str,
    /// The payload without the `+`/`-`/space marker, still carrying its line ending.
    value: &'a str,
}

#[derive(Debug)]
struct RawHunk<'a> {
    header: HunkHeader,
    lines: Vec<RawLine<'a>>,
}

#[derive(Debug)]
struct ParsedSection<'a> {
    /// First line index of the section, and one past its last line.
    line_range: (usize, usize),
    source_file: Option<String>,
    target_file: Option<String>,
    /// The `diff --git`, mode, index, similarity and rename lines, verbatim.
    metadata: Vec<&'a str>,
    /// The `---` and `+++` lines, verbatim.
    source_line: Option<&'a str>,
    target_line: Option<&'a str>,
    rename_from: Option<String>,
    rename_to: Option<String>,
    edit_type: EditType,
    is_binary: bool,
    hunks: Vec<RawHunk<'a>>,
    added: i64,
    removed: i64,
}

/// Find the file sections of a diff.
///
/// A git diff starts each section with `diff --git`; a bare unified diff (a pasted patch, a
/// `---`/`+++` pair with no git header) is one section. Text with neither yields no sections,
/// which is what upstream unidiff does for a blob without a file header.
fn split_sections(diff_text: &str) -> Vec<(usize, usize)> {
    let lines = split_lines_with_endings(diff_text);
    let starts: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| line.starts_with("diff --git "))
        .map(|(index, _)| index)
        .collect();
    if !starts.is_empty() {
        let mut sections = Vec::with_capacity(starts.len());
        for (position, start) in starts.iter().enumerate() {
            let end = starts.get(position + 1).copied().unwrap_or(lines.len());
            sections.push((*start, end));
        }
        return sections;
    }
    let has_file_header = lines.iter().enumerate().any(|(index, line)| {
        line.starts_with("--- ") && lines.get(index + 1).is_some_and(|next| next.starts_with("+++ "))
    });
    if has_file_header {
        vec![(0, lines.len())]
    } else {
        Vec::new()
    }
}

fn parse_sections(diff_text: &str) -> Result<Vec<ParsedSection<'_>>> {
    let lines = split_lines_with_endings(diff_text);
    let ranges = split_sections(diff_text);
    let mut sections = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        sections.push(parse_section(&lines, start, end)?);
    }
    Ok(sections)
}

fn parse_section<'a>(lines: &[&'a str], start: usize, end: usize) -> Result<ParsedSection<'a>> {
    let header_line = lines[start];
    let mut source_file: Option<String> = None;
    let mut target_file: Option<String> = None;
    if let Some(captures) = RE_DIFF_GIT.captures(header_line) {
        let quoted = (
            captures.name("a").map(|value| value.as_str()),
            captures.name("b").map(|value| value.as_str()),
        );
        let (source, target) = split_header_paths(quoted, header_line);
        source_file = source;
        target_file = target;
    }
    let mut metadata: Vec<&'a str> = Vec::new();
    let mut source_line: Option<&'a str> = None;
    let mut target_line: Option<&'a str> = None;
    if header_line.starts_with("diff --git ") {
        metadata.push(header_line);
    }
    let mut rename_from: Option<String> = None;
    let mut rename_to: Option<String> = None;
    let mut edit_type = EditType::Modified;
    let mut is_binary = false;
    let mut hunks: Vec<RawHunk<'a>> = Vec::new();
    let mut added = 0;
    let mut removed = 0;
    let mut index = if header_line.starts_with("diff --git ") {
        start + 1
    } else {
        start
    };

    while index < end {
        let line = lines[index];
        if line.starts_with("@@") {
            let header = parse_hunk_header(line)
                .ok_or_else(|| PragentError::Diff(format!("unparsable hunk header: {}", line.trim_end())))?;
            let mut hunk = RawHunk {
                header: header.clone(),
                lines: Vec::new(),
            };
            index += 1;
            let mut source_remaining = header.size1;
            let mut target_remaining = header.size2;
            while source_remaining > 0 || target_remaining > 0 {
                let Some(payload) = lines.get(index).copied() else {
                    return Err(PragentError::Diff(format!(
                        "hunk at {} ends before its declared line counts",
                        line.trim_end()
                    )));
                };
                let (kind, value) = match payload.as_bytes().first() {
                    // The marker belongs to the line before it and consumes no counts.
                    Some(b'\\') => (HunkLineKind::NoNewline, payload),
                    Some(b'+') => {
                        target_remaining -= 1;
                        added += 1;
                        (HunkLineKind::Added, &payload[1..])
                    }
                    Some(b'-') => {
                        source_remaining -= 1;
                        removed += 1;
                        (HunkLineKind::Removed, &payload[1..])
                    }
                    Some(b' ') => {
                        source_remaining -= 1;
                        target_remaining -= 1;
                        (HunkLineKind::Context, &payload[1..])
                    }
                    // An empty body line is a context line with no marker; unidiff renders it
                    // back with a leading space.
                    None | Some(b'\n' | b'\r') => {
                        source_remaining -= 1;
                        target_remaining -= 1;
                        (HunkLineKind::Context, payload)
                    }
                    _ => {
                        return Err(PragentError::Diff(format!(
                            "unexpected line inside the hunk at {}: {}",
                            line.trim_end(),
                            payload.trim_end()
                        )));
                    }
                };
                hunk.lines.push(RawLine {
                    kind,
                    raw: payload,
                    value,
                });
                index += 1;
            }
            // A `\ No newline at end of file` marker after the last payload line belongs to it,
            // and a blank separator line stays with the hunk.
            while let Some(payload) = lines.get(index).copied() {
                let kind = if payload.starts_with('\\') {
                    HunkLineKind::NoNewline
                } else if payload.trim_end_matches(['\r', '\n']).is_empty() && !payload.is_empty() {
                    HunkLineKind::Separator
                } else {
                    break;
                };
                hunk.lines.push(RawLine {
                    kind,
                    raw: payload,
                    value: payload,
                });
                index += 1;
            }
            hunks.push(hunk);
            continue;
        }
        let text = line.trim_end_matches(['\r', '\n']);
        let mut keep_as_metadata = true;
        if let Some(path) = text.strip_prefix("--- ") {
            // `git diff` writes the path alone; other producers append a tab and a timestamp,
            // which stays in the raw header line that is replayed into the patch.
            source_file = Some(path.split_once('\t').map_or(path, |(name, _)| name).to_owned());
            source_line = Some(line);
            keep_as_metadata = false;
        } else if let Some(path) = text.strip_prefix("+++ ") {
            target_file = Some(path.split_once('\t').map_or(path, |(name, _)| name).to_owned());
            target_line = Some(line);
            keep_as_metadata = false;
        } else if text.starts_with("new file mode") {
            edit_type = EditType::Added;
        } else if text.starts_with("deleted file mode") {
            edit_type = EditType::Deleted;
        } else if let Some(path) = text.strip_prefix("rename from ") {
            edit_type = EditType::Renamed;
            rename_from = Some(unquote_git_path(path));
        } else if let Some(path) = text.strip_prefix("rename to ") {
            edit_type = EditType::Renamed;
            rename_to = Some(unquote_git_path(path));
        } else if text.starts_with("Binary files ") || text.starts_with("GIT binary patch") {
            is_binary = true;
        }
        if keep_as_metadata {
            metadata.push(line);
        }
        index += 1;
    }

    Ok(ParsedSection {
        line_range: (start, end),
        source_file,
        target_file,
        metadata,
        source_line,
        target_line,
        rename_from,
        rename_to,
        edit_type,
        is_binary,
        hunks,
        added,
        removed,
    })
}

/// Tokenise the two paths of a `diff --git` header, preferring a midpoint split when both sides
/// name the same file, as the supplied-diff provider does for ambiguous ` b/` substrings.
fn split_header_paths(quoted: (Option<&str>, Option<&str>), header: &str) -> (Option<String>, Option<String>) {
    let mut source = quoted.0.map(ToOwned::to_owned);
    let mut target = quoted.1.map(ToOwned::to_owned);
    if let Some(rest) = header.strip_prefix("diff --git a/") {
        let rest = rest.trim_end_matches(['\r', '\n']);
        let path_length = (rest.len() as i64 - 3) / 2;
        if path_length > 0 {
            let path_length = path_length as usize;
            if rest.len() == 2 * path_length + 3
                && rest.get(path_length..path_length + 3) == Some(" b/")
                && rest.get(..path_length) == rest.get(path_length + 3..)
            {
                let path = rest.get(..path_length).map(ToOwned::to_owned);
                source.clone_from(&path);
                target = path;
            }
        }
    }
    (source, target)
}

/// Whether a payload line carries its own ` `/`+`/`-`/`\` marker.
fn starts_with_marker(line: &str) -> bool {
    matches!(line.as_bytes().first(), Some(b' ' | b'+' | b'-' | b'\\'))
}

/// Render one section the way `unidiff.PatchedFile.__str__` does, which is what Python stores as
/// `FilePatchInfo.patch`.
///
/// The metadata lines are replayed verbatim, then the `---`/`+++` headers, then every hunk with a
/// normalised header (`@@ -s,l +s,l @@` always carries both lengths) and the payload lines. A
/// hunk-less file, such as a pure rename, keeps its metadata only.
fn render_patch(section: &ParsedSection<'_>) -> String {
    let mut patch = String::new();
    for line in &section.metadata {
        patch.push_str(line);
    }
    if section.hunks.is_empty() || section.is_binary {
        return patch;
    }
    for line in [section.source_line, section.target_line].into_iter().flatten() {
        patch.push_str(line);
    }
    for hunk in &section.hunks {
        let header = &hunk.header;
        patch.push_str(&format!(
            "@@ -{},{} +{},{} @@",
            header.start1, header.size1, header.start2, header.size2
        ));
        if !header.section_header.is_empty() {
            patch.push(' ');
            patch.push_str(&header.section_header);
        }
        patch.push('\n');
        for line in &hunk.lines {
            if line.kind == HunkLineKind::Context && !starts_with_marker(line.raw) {
                patch.push(' ');
            }
            patch.push_str(line.raw);
        }
    }
    patch
}

/// Parse a unified diff into one [`FilePatchInfo`] per file.
///
/// `base_file` and `head_file` stay empty: the provider fills them from the working tree and by
/// reverse-applying the patch ([`reconstruct_base_file_checked`]). Binary files are skipped, and
/// `patch` keeps its `---`/`+++` headers so the patch can be reverse-applied; the provider
/// normalises it to hunk-only afterwards.
///
/// # Errors
///
/// Returns [`PragentError::Diff`] for a diff that cannot be parsed: a hunk header that does not
/// parse, a hunk that ends before its declared line counts, or a payload line that is not a
/// context, added, removed or no-newline line. Python raises `UnidiffParseError` for the same
/// input.
pub fn parse_unified_diff(diff_text: &str) -> Result<Vec<FilePatchInfo>> {
    if diff_text.is_empty() {
        return Ok(Vec::new());
    }
    let normalized = normalize_metadata_line_endings(diff_text);
    let mut files = Vec::new();
    for section in parse_sections(&normalized)? {
        if section.is_binary {
            tracing::debug!(
                path = section.target_file.as_deref().unwrap_or_default(),
                "skipping binary file in diff"
            );
            continue;
        }
        let source = section.source_file.clone().unwrap_or_default();
        let target = section.target_file.clone().unwrap_or_default();
        let path = if section.edit_type == EditType::Deleted {
            &source
        } else {
            &target
        };
        let filename = strip_diff_path_prefix(Some(path)).unwrap_or_default();
        let old_filename = if section.edit_type == EditType::Renamed {
            strip_diff_path_prefix(Some(&source))
        } else {
            None
        };
        let patch = render_patch(&section);
        let mut file = FilePatchInfo::new(filename, patch, section.edit_type);
        file.old_filename = old_filename;
        file.num_plus_lines = section.added;
        file.num_minus_lines = section.removed;
        files.push(file);
    }
    Ok(files)
}

/// Parse a supplied unified diff, reconstructing both sides from the hunk payload.
///
/// This is the splitter behind the pasted-diff and plain-diff providers: the patch is stored
/// hunk-only, `base_file`/`head_file` are best-effort reconstructions from the `+`/`-`/context
/// lines, and `head_file_is_complete` is `false` because the head side is only what the diff
/// shows. Text with no file header yields an empty list rather than an error, so an unrelated
/// blob degrades to "no files" the way Python's provider does.
///
/// # Errors
///
/// Returns [`PragentError::Diff`] under the same conditions as [`parse_unified_diff`].
pub fn parse_supplied_diff(diff_text: &str) -> Result<Vec<FilePatchInfo>> {
    if diff_text.is_empty() {
        return Ok(Vec::new());
    }
    let normalized = normalize_metadata_line_endings(diff_text);
    let lines = split_lines_with_endings(&normalized);
    let ranges = split_sections(&normalized);
    let mut files = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        let section = parse_section(&lines, start, end)?;
        if section.is_binary {
            continue;
        }
        let source = section
            .source_file
            .as_deref()
            .map(normalize_file_header_path)
            .unwrap_or_default();
        let mut target = section
            .target_file
            .as_deref()
            .map(normalize_file_header_path)
            .unwrap_or_default();
        if let Some(renamed) = section.rename_to.as_deref() {
            target = normalize_file_header_path(renamed);
        }
        let old_filename = section
            .rename_from
            .as_deref()
            .map(normalize_file_header_path)
            .or_else(|| {
                // The header is ambiguous when a path contains " b/", so a differing a/b path
                // is only reported as a rename when nothing said so explicitly.
                (!matches!(section.edit_type, EditType::Added | EditType::Deleted)
                    && !source.is_empty()
                    && source != target)
                    .then(|| source.clone())
            });
        let mut base_lines = String::new();
        let mut head_lines = String::new();
        for hunk in &section.hunks {
            for line in &hunk.lines {
                match line.kind {
                    HunkLineKind::Added => head_lines.push_str(line.value),
                    HunkLineKind::Removed => base_lines.push_str(line.value),
                    HunkLineKind::Context => {
                        base_lines.push_str(line.value);
                        head_lines.push_str(line.value);
                    }
                    HunkLineKind::NoNewline | HunkLineKind::Separator => {}
                }
            }
        }
        let (line_start, line_end) = section.line_range;
        let section_text: String = lines[line_start..line_end].concat();
        let patch = to_hunk_only_patch(&section_text).to_owned();
        let (num_plus_lines, num_minus_lines) = count_patch_lines(&patch);
        let filename = if target.is_empty() { source } else { target };
        let mut file = FilePatchInfo::new(filename, patch, section.edit_type);
        file.base_file = base_lines;
        file.head_file = head_lines;
        file.old_filename = old_filename;
        file.num_plus_lines = num_plus_lines;
        file.num_minus_lines = num_minus_lines;
        file.head_file_is_complete = false;
        files.push(file);
    }
    Ok(files)
}

/// `_normalize_file_header_path` from the supplied-diff provider: drop the tab git appends to a
/// `---`/`+++` path that contains a space, unquote, and map `/dev/null` to no path at all.
fn normalize_file_header_path(path: &str) -> String {
    let path = unquote_git_path(path.trim_end_matches('\t'));
    if path == "/dev/null" {
        return String::new();
    }
    path.strip_prefix("a/")
        .or_else(|| path.strip_prefix("b/"))
        .unwrap_or(&path)
        .to_owned()
}

/// Reverse-apply a patch to the head file, returning the base content.
///
/// `None` means the patch does not describe this head file: it is unparsable, covers a file
/// count other than one, a hunk is out of order or out of bounds, or a context or added line
/// does not match. The plain-diff provider then runs patch-only instead of trusting a wrong
/// reconstruction.
#[must_use]
pub fn reconstruct_base_file_checked(head_file_str: &str, patch_str: &str) -> Option<String> {
    if patch_str.is_empty() {
        return None;
    }
    let sections = parse_sections(patch_str).ok()?;
    if sections.len() != 1 {
        return None;
    }
    let section = &sections[0];
    // A file in a unified diff needs both side headers.
    if section.source_file.is_none() || section.target_file.is_none() {
        return None;
    }

    let head_lines = split_diff_lines(head_file_str);
    let head_len = head_lines.len() as i64;
    let mut base_lines: Vec<&str> = Vec::new();
    let mut head_index: i64 = 0;
    // Whether the base ends with a newline, when a `\ No newline at end of file` marker says so;
    // `None` leaves it to the head file.
    let mut base_ends_with_newline: Option<bool> = None;

    for hunk in &section.hunks {
        // 1-based to 0-based. A hunk with no head lines (a pure deletion, as in `git diff -U0`,
        // or a file emptied of all lines) numbers the line *before* the change instead, so its
        // start already is the 0-based insertion point.
        let hunk_head_start = if hunk.header.size2 == 0 {
            hunk.header.start2
        } else {
            hunk.header.start2 - 1
        };
        if hunk_head_start < head_index || hunk_head_start > head_len {
            return None; // out-of-order or out-of-bounds hunk
        }
        base_lines.extend_from_slice(&head_lines[head_index as usize..hunk_head_start as usize]);
        head_index = hunk_head_start;

        let mut previous: Option<HunkLineKind> = None;
        for line in &hunk.lines {
            if line.kind == HunkLineKind::NoNewline {
                // The marker applies to the line before it: a removed or context line is the
                // base's last line, so the base has no final newline. Marked only on an added
                // line, the head lacks it and the base's last line has one.
                match previous {
                    // A marker after an added line means the head lacks the newline.
                    Some(HunkLineKind::Added) => {
                        if base_ends_with_newline.is_none() {
                            base_ends_with_newline = Some(true);
                        }
                    }
                    Some(_) => base_ends_with_newline = Some(false),
                    None => {}
                }
                continue;
            }
            previous = Some(line.kind);
            let value = line.value.strip_suffix('\n').unwrap_or(line.value);
            let value = value.strip_suffix('\r').unwrap_or(value);
            match line.kind {
                HunkLineKind::Context => {
                    let current = *head_lines.get(head_index as usize)?;
                    if current != value {
                        return None;
                    }
                    base_lines.push(current);
                    head_index += 1;
                }
                HunkLineKind::Added => {
                    let current = *head_lines.get(head_index as usize)?;
                    if current != value {
                        return None;
                    }
                    head_index += 1;
                }
                HunkLineKind::Removed => base_lines.push(value),
                HunkLineKind::NoNewline | HunkLineKind::Separator => {}
            }
        }
    }

    base_lines.extend_from_slice(&head_lines[head_index as usize..]);
    let mut result = base_lines.join("\n");
    // Preserve a trailing newline only when the base actually has content; an empty base (for
    // example reversing an add-file patch) stays "" so `extend_patch` treats it as no original
    // file.
    let base_ends_with_newline =
        base_ends_with_newline.unwrap_or_else(|| head_file_str.is_empty() || head_file_str.ends_with('\n'));
    if !base_lines.is_empty() && base_ends_with_newline {
        result.push('\n');
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sections(diff: &str) -> Vec<ParsedSection<'_>> {
        parse_sections(diff).expect("a parsable diff")
    }

    #[test]
    fn unquote_handles_octal_and_c_escapes() {
        assert_eq!(unquote_git_path("plain/path.rs"), "plain/path.rs");
        assert_eq!(unquote_git_path(r#""a/f\303\266.py""#), "a/fö.py");
        assert_eq!(unquote_git_path("\"a/tab\\there\""), "a/tab\there");
        assert_eq!(unquote_git_path("\"a/quote\\\"here\""), "a/quote\"here");
        assert_eq!(unquote_git_path("\"a/back\\\\slash\""), "a/back\\slash");
    }

    #[test]
    fn strip_prefix_drops_the_side_marker() {
        assert_eq!(strip_diff_path_prefix(Some("a/foo.py")).as_deref(), Some("foo.py"));
        assert_eq!(strip_diff_path_prefix(Some("b/foo.py")).as_deref(), Some("foo.py"));
        assert_eq!(strip_diff_path_prefix(Some("/dev/null")).as_deref(), Some("/dev/null"));
        assert_eq!(strip_diff_path_prefix(None), None);
    }

    #[test]
    fn metadata_line_endings_are_normalised_but_payload_is_not() {
        let diff =
            "diff --git a/a.py b/a.py\r\n--- a/a.py\r\n+++ b/a.py\r\n@@ -1,2 +1,2 @@\r\n--- not a header\r\n-x\r\n";
        let normalized = normalize_metadata_line_endings(diff);
        assert!(
            normalized
                .starts_with("diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,2 @@\n--- not a header\r\n")
        );
        assert!(normalized.ends_with("-x\r\n"));
    }

    #[test]
    fn a_payload_line_that_looks_like_a_file_header_stays_in_its_hunk() {
        let diff =
            "diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n--- removed header\n+++ added header\n";
        let parsed = sections(diff);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].hunks.len(), 1);
        assert_eq!(parsed[0].hunks[0].lines.len(), 2);
        assert_eq!((parsed[0].added, parsed[0].removed), (1, 1));
        assert_eq!(parsed[0].source_file.as_deref(), Some("a/a.txt"));
    }

    #[test]
    fn a_truncated_hunk_is_a_typed_error() {
        let diff = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,3 +1,3 @@\n one\n";
        assert!(matches!(parse_unified_diff(diff), Err(PragentError::Diff(_))));
    }

    #[test]
    fn quoted_paths_split_into_two_files() {
        let diff = "diff --git \"a/with space.py\" \"b/with space.py\"\n--- \"a/with space.py\"\n+++ \"b/with space.py\"\n@@ -1 +1 @@\n-a\n+b\n";
        let files = parse_unified_diff(diff).expect("a parsable diff");
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].filename, "with space.py");
    }

    #[test]
    fn binary_sections_are_skipped() {
        let diff = "diff --git a/x.png b/x.png\nindex 1..2 100644\nBinary files a/x.png and b/x.png differ\n";
        assert!(parse_unified_diff(diff).expect("a parsable diff").is_empty());
    }

    #[test]
    fn added_and_deleted_files_report_the_surviving_path() {
        let added = "diff --git a/new.py b/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/new.py\n@@ -0,0 +1,2 @@\n+hello\n+world\n";
        let files = parse_unified_diff(added).expect("a parsable diff");
        assert_eq!(files[0].filename, "new.py");
        assert_eq!(files[0].edit_type, EditType::Added);
        assert_eq!((files[0].num_plus_lines, files[0].num_minus_lines), (2, 0));

        let deleted = "diff --git a/gone.py b/gone.py\ndeleted file mode 100644\n--- a/gone.py\n+++ /dev/null\n@@ -1,1 +0,0 @@\n-bye\n";
        let files = parse_unified_diff(deleted).expect("a parsable diff");
        assert_eq!(files[0].filename, "gone.py");
        assert_eq!(files[0].edit_type, EditType::Deleted);
        assert_eq!((files[0].num_plus_lines, files[0].num_minus_lines), (0, 1));
    }

    #[test]
    fn a_rename_keeps_both_names() {
        let diff =
            "diff --git a/old.py b/renamed.py\nsimilarity index 100%\nrename from old.py\nrename to renamed.py\n";
        let files = parse_unified_diff(diff).expect("a parsable diff");
        assert_eq!(files[0].filename, "renamed.py");
        assert_eq!(files[0].edit_type, EditType::Renamed);
        assert_eq!(files[0].old_filename.as_deref(), Some("old.py"));
        assert_eq!((files[0].num_plus_lines, files[0].num_minus_lines), (0, 0));

        let supplied = parse_supplied_diff(diff).expect("a parsable diff");
        assert_eq!(supplied[0].filename, "renamed.py");
        assert_eq!(supplied[0].old_filename.as_deref(), Some("old.py"));
    }

    #[test]
    fn supplied_diff_reconstructs_both_sides() {
        let diff = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,2 @@\n keep\n-gone\n+added\n";
        let files = parse_supplied_diff(diff).expect("a parsable diff");
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].base_file, "keep\ngone\n");
        assert_eq!(files[0].head_file, "keep\nadded\n");
        assert_eq!(files[0].patch, "@@ -1,2 +1,2 @@\n keep\n-gone\n+added\n");
        assert!(!files[0].head_file_is_complete);
        assert_eq!((files[0].num_plus_lines, files[0].num_minus_lines), (1, 1));
    }

    #[test]
    fn text_without_a_file_header_yields_nothing() {
        assert!(parse_unified_diff("just some text\n").expect("no error").is_empty());
        assert!(reconstruct_base_file_checked("a\n", "just some text\n").is_none());
    }

    #[test]
    fn reverse_patch_reconstructs_the_base() {
        let patch = "--- a/foo.py\n+++ b/foo.py\n@@ -1,3 +1,3 @@\n line1\n-line2\n+line2-changed\n line3\n";
        assert_eq!(
            reconstruct_base_file_checked("line1\nline2-changed\nline3\n", patch).as_deref(),
            Some("line1\nline2\nline3\n")
        );
        assert_eq!(reconstruct_base_file_checked("other\n", patch), None);
    }
}
