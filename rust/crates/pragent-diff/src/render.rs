//! Rendering a patch for a prompt: numbered hunks, a line-range selection, and the notice for a
//! file whose content the provider could not read.
//!
//! Ports the rendering half of `pr_agent/algo/git_patch_processing.py`
//! (`decouple_and_convert_to_hunks_with_lines_numbers`, `extract_hunk_lines_from_patch`) plus
//! `_unreadable_file_notice` from `pr_agent/algo/pr_processing.py`. The text these produce is
//! spent on a prompt, so it has to match Python byte for byte.

pub use crate::patch::count_patch_lines;

use pragent_core::{EditType, FilePatchInfo};

use crate::patch::{NO_NEWLINE_AT_EOF_MARKER, parse_hunk_header, quote_diff_filename, split_diff_lines};

/// Render a patch as new/old hunks with the head-side line numbers in front of each line.
///
/// A file header (`## File: 'path'`) starts the block; a deleted file is reported by name
/// instead of showing its removed lines. A hunk that only deletes lines still shows its new
/// hunk, because a model that sees only removals loses track of the surrounding code.
#[must_use]
pub fn decouple_and_convert_to_hunks_with_lines_numbers(patch: &str, file: Option<&FilePatchInfo>) -> String {
    let header = match file {
        Some(file) if file.edit_type == EditType::Deleted => {
            return format!("\n\n## File {} was deleted\n", quote_diff_filename(&file.filename));
        }
        Some(file) => format!("\n\n## File: {}\n", quote_diff_filename(&file.filename)),
        None => String::new(),
    };
    let mut rendered_hunks: Vec<String> = vec![header];
    let patch_lines = split_diff_lines(patch);
    let mut new_content_lines: Vec<&str> = Vec::new();
    let mut old_content_lines: Vec<&str> = Vec::new();
    let mut header_line: Option<&str> = None;
    let mut start2 = 0;
    let mut skip_hunk = false;

    // The trailing `None` finishes the last hunk through the same path as a hunk followed by
    // another header.
    for index in 0..=patch_lines.len() {
        let line = patch_lines.get(index).copied();
        if line == Some(NO_NEWLINE_AT_EOF_MARKER) {
            continue;
        }
        if line.is_none() || line.is_some_and(|line| line.starts_with("@@")) {
            let mut hunk_start2 = None;
            if let Some(header_line_in) = line {
                let Some(hunk_header) = parse_hunk_header(header_line_in) else {
                    tracing::warn!(
                        line = header_line_in,
                        "skipping a line that starts with '@@' but is not a unified hunk header"
                    );
                    skip_hunk = true;
                    continue;
                };
                hunk_start2 = Some(hunk_header.start2);
            }
            flush_hunk(
                &mut rendered_hunks,
                header_line,
                &new_content_lines,
                &old_content_lines,
                start2,
            );
            let Some(hunk_start2) = hunk_start2 else {
                break;
            };
            skip_hunk = false;
            header_line = line;
            start2 = hunk_start2;
            new_content_lines.clear();
            old_content_lines.clear();
            continue;
        }
        let Some(line) = line else { continue };
        if skip_hunk {
            continue;
        }
        if header_line.is_none() {
            // Unified-diff file metadata before the first hunk is not part of any hunk.
            continue;
        }
        if line.starts_with('+') {
            new_content_lines.push(line);
        } else if line.starts_with('-') {
            old_content_lines.push(line);
        } else {
            // An empty line before the next hunk header, or at the very end, is framing rather
            // than hunk content.
            if line.is_empty() && index > 0 {
                let next = patch_lines.get(index + 1);
                if next.is_some_and(|next| next.starts_with("@@")) || next.is_none() {
                    continue;
                }
            }
            new_content_lines.push(line);
            old_content_lines.push(line);
        }
    }

    let mut rendered = rendered_hunks.concat();
    trim_line_endings(&mut rendered);
    rendered
}

/// Render one completed hunk, appending it to `rendered_hunks` when it has content.
fn flush_hunk(
    rendered_hunks: &mut Vec<String>,
    header_line: Option<&str>,
    new_content_lines: &[&str],
    old_content_lines: &[&str],
    start2: i64,
) {
    let Some(header_line) = header_line else {
        return;
    };
    if new_content_lines.is_empty() && old_content_lines.is_empty() {
        return;
    }
    let is_plus_lines = new_content_lines.iter().any(|line| line.starts_with('+'));
    let is_minus_lines = old_content_lines.iter().any(|line| line.starts_with('-'));
    let mut hunk = format!("\n{header_line}");
    // Always present the new hunk for the section, otherwise the LLM gets confused.
    if is_plus_lines || is_minus_lines {
        hunk.push_str("\n__new hunk__\n");
        for (offset, line) in new_content_lines.iter().enumerate() {
            hunk.push_str(&format!("{} {line}\n", start2 + offset as i64));
        }
    }
    if is_minus_lines {
        trim_line_endings(&mut hunk);
        hunk.push_str("\n__old hunk__\n");
        for line in old_content_lines {
            hunk.push_str(line);
            hunk.push('\n');
        }
    }
    rendered_hunks.push(hunk);
}

fn trim_line_endings(text: &mut String) {
    while text.ends_with('\n') || text.ends_with('\r') {
        text.pop();
    }
}

/// A line range a caller asked for, in the shape Python's `extract_hunk_lines_from_patch`
/// accepts: the numbers arrive as text, and an unparsable range selects nothing instead of
/// failing.
#[derive(Debug, Clone, Copy)]
pub struct HunkSelection<'a> {
    /// File the range belongs to; rendered in the header.
    pub file_name: &'a str,
    /// First line of the range, as text so an unparsable value behaves like Python's.
    pub line_start: &'a str,
    /// Last line of the range, inclusive.
    pub line_end: &'a str,
    /// Side the range is anchored to: `left`, `right`, or anything else for no selection.
    pub side: &'a str,
    /// Side the range *starts* on, when it differs from `side` (a range crossing a hunk).
    pub start_side: Option<&'a str>,
    /// Whether trailing line endings are stripped from both results.
    pub remove_trailing_chars: bool,
}

impl<'a> HunkSelection<'a> {
    /// A selection on one side of the diff, with trailing line endings removed.
    #[must_use]
    pub fn new(file_name: &'a str, line_start: &'a str, line_end: &'a str, side: &'a str) -> Self {
        Self {
            file_name,
            line_start,
            line_end,
            side,
            start_side: None,
            remove_trailing_chars: true,
        }
    }

    /// Keep the raw trailing line endings in both results.
    #[must_use]
    pub fn keep_trailing_chars(mut self) -> Self {
        self.remove_trailing_chars = false;
        self
    }

    /// Anchor the start of the range to a different side than its end.
    #[must_use]
    pub fn starting_on(mut self, start_side: &'a str) -> Self {
        self.start_side = Some(start_side);
        self
    }
}

/// The hunk the selection is currently inside.
struct HunkCursor {
    start1: i64,
    size1: i64,
    start2: i64,
    size2: i64,
    left_pos: i64,
    right_pos: i64,
    selected_lines_num: i64,
}

/// Select the requested line range from a patch.
///
/// Returns the rendered hunks that overlap the range and the selected payload lines. A range
/// that selects nothing returns an empty selection, and an unparsable range selects nothing at
/// all, matching Python's warn-and-continue behaviour.
#[must_use]
pub fn extract_hunk_lines_from_patch(patch: &str, selection: &HunkSelection<'_>) -> (String, String) {
    let line_start = parse_line_number(selection.line_start, selection.file_name);
    let line_end = parse_line_number(selection.line_end, selection.file_name);
    let mut patch_with_lines = format!("\n\n## File: {}\n\n", quote_diff_filename(selection.file_name));
    let mut selected_lines = String::new();
    let patch_lines = split_diff_lines(patch);
    let side_lower = selection.side.to_lowercase();
    let mut start_side_lower = selection.start_side.unwrap_or_default().to_lowercase();
    if !matches!(start_side_lower.as_str(), "left" | "right") {
        start_side_lower.clone_from(&side_lower);
    }
    let mixed_sides = matches!(side_lower.as_str(), "left" | "right") && start_side_lower != side_lower;

    let mut hunk: Option<HunkCursor> = None;
    let mut skip_hunk = false;

    for line in &patch_lines {
        if *line == NO_NEWLINE_AT_EOF_MARKER {
            continue;
        }
        if line.starts_with("@@") {
            let Some(header) = parse_hunk_header(line) else {
                tracing::warn!(
                    line = line,
                    "skipping a line that starts with '@@' but is not a hunk header"
                );
                skip_hunk = true;
                hunk = None;
                continue;
            };
            skip_hunk = false;
            let cursor = HunkCursor {
                start1: header.start1,
                size1: header.size1,
                start2: header.start2,
                size2: header.size2,
                left_pos: header.start1 + i64::from(header.size1 == 0),
                right_pos: header.start2 + i64::from(header.size2 == 0),
                selected_lines_num: 0,
            };

            // Keep every hunk that overlaps the requested range, so a range spanning multiple
            // hunks is not silently truncated.
            let keep = if mixed_sides {
                let (hunk_end_start, hunk_start_end) = if start_side_lower == "left" {
                    (
                        if cursor.size1 > 0 {
                            cursor.start1 + cursor.size1 - 1
                        } else {
                            cursor.start1
                        },
                        if cursor.size2 > 0 {
                            cursor.start2
                        } else {
                            cursor.start2 + 1
                        },
                    )
                } else {
                    (
                        if cursor.size2 > 0 {
                            cursor.start2 + cursor.size2 - 1
                        } else {
                            cursor.start2
                        },
                        if cursor.size1 > 0 {
                            cursor.start1
                        } else {
                            cursor.start1 + 1
                        },
                    )
                };
                line_start > 0 && line_end > 0 && line_start <= hunk_end_start && hunk_start_end <= line_end
            } else if side_lower == "left" {
                cursor.size1 > 0 && line_end >= cursor.start1 && line_start < cursor.start1 + cursor.size1
            } else if side_lower == "right" {
                cursor.size2 > 0 && line_end >= cursor.start2 && line_start < cursor.start2 + cursor.size2
            } else {
                true
            };
            if !keep {
                skip_hunk = true;
                hunk = None;
                continue;
            }
            hunk = Some(cursor);
            patch_with_lines.push('\n');
            patch_with_lines.push_str(line);
            patch_with_lines.push('\n');
            continue;
        }
        if skip_hunk {
            continue;
        }
        if mixed_sides {
            let Some(cursor) = hunk.as_mut() else {
                // Metadata before the first hunk is not part of the selection.
                continue;
            };
            let (started, not_ended) = if start_side_lower == "left" {
                (
                    if line.starts_with('+') {
                        cursor.left_pos > line_start
                    } else {
                        cursor.left_pos >= line_start
                    },
                    cursor.right_pos <= line_end,
                )
            } else {
                (
                    if line.starts_with('-') {
                        cursor.right_pos > line_start
                    } else {
                        cursor.right_pos >= line_start
                    },
                    cursor.left_pos <= line_end,
                )
            };
            if started && not_ended {
                selected_lines.push_str(line);
                selected_lines.push('\n');
            }
            if !line.starts_with('+') {
                cursor.left_pos += 1;
            }
            if !line.starts_with('-') {
                cursor.right_pos += 1;
            }
        } else if side_lower == "left" || side_lower == "right" {
            let is_left = side_lower == "left";
            let (hunk_start, selected_so_far) = match hunk.as_ref() {
                Some(cursor) => (
                    if is_left { cursor.start1 } else { cursor.start2 },
                    cursor.selected_lines_num,
                ),
                // Before the first hunk Python's placeholder start of -1 never matches, and the
                // counter it advances is reset by the next header.
                None => (-1, 0),
            };
            let line_exists_on_side = !line.starts_with(if is_left { '+' } else { '-' });
            let position = hunk_start + selected_so_far;
            let in_range = line_start <= position && position <= line_end;
            if in_range && (line_exists_on_side || !is_left) {
                selected_lines.push_str(line);
                selected_lines.push('\n');
            }
            if line_exists_on_side && let Some(cursor) = hunk.as_mut() {
                cursor.selected_lines_num += 1;
            }
        }
        patch_with_lines.push_str(line);
        patch_with_lines.push('\n');
    }

    if selection.remove_trailing_chars {
        trim_line_endings(&mut patch_with_lines);
        trim_line_endings(&mut selected_lines);
    }
    (patch_with_lines, selected_lines)
}

fn parse_line_number(value: &str, file_name: &str) -> i64 {
    match value.trim().parse::<i64>() {
        Ok(number) => number,
        Err(_) => {
            tracing::warn!(value, file = file_name, "ignoring an invalid line number");
            -1
        }
    }
}

/// The placeholder for a file whose content the provider could not read.
///
/// A failed fetch leaves the file without a trustworthy patch. Dropping it would make the gap
/// invisible: the model would report on the pull request while quietly skipping a changed file,
/// which reads the same as a clean file. The notice keeps the failure visible so the model can
/// flag the file for manual review.
#[must_use]
pub fn unreadable_file_notice(file: &FilePatchInfo) -> String {
    format!(
        "\n\n## File: {}\n\n\
> **This file could not be read.** PR-Agent failed to fetch its contents, so no diff is available and nothing in it \
was reviewed. Do not assume this file is correct, unchanged, or free of issues: flag it for manual review.\n",
        quote_diff_filename(&file.filename)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str, patch: &str, edit_type: EditType) -> FilePatchInfo {
        FilePatchInfo::new(name, patch, edit_type)
    }

    const SAMPLE_PATCH: &str =
        "@@ -1,4 +1,5 @@\n def first():\n-    return 1\n+    return 2\n+\n \n def second():\n     return 3\n";

    #[test]
    fn numbered_hunks_match_the_recorded_python_output() {
        let rendered = decouple_and_convert_to_hunks_with_lines_numbers(
            SAMPLE_PATCH,
            Some(&file("a.py", SAMPLE_PATCH, EditType::Modified)),
        );
        assert_eq!(
            rendered,
            "\n\n## File: 'a.py'\n\n@@ -1,4 +1,5 @@\n__new hunk__\n1  def first():\n2 +    return 2\n3 +\n4  \n5  def second():\n6      return 3\n__old hunk__\n def first():\n-    return 1\n \n def second():\n     return 3"
        );
    }

    #[test]
    fn a_deleted_file_is_reported_by_name() {
        let rendered = decouple_and_convert_to_hunks_with_lines_numbers(
            "@@ -1 +0,0 @@\n-gone",
            Some(&file("a.py", "", EditType::Deleted)),
        );
        assert_eq!(rendered, "\n\n## File 'a.py' was deleted\n");
    }

    #[test]
    fn a_no_newline_marker_is_not_rendered() {
        let patch = "@@ -1 +1 @@\n-old\n+new\n\\ No newline at end of file";
        let rendered = decouple_and_convert_to_hunks_with_lines_numbers(patch, None);
        assert_eq!(rendered, "\n@@ -1 +1 @@\n__new hunk__\n1 +new\n__old hunk__\n-old");
    }

    #[test]
    fn a_garbage_hunk_header_skips_its_body() {
        let patch = "@@ not a header @@\n-garbage\n@@ -1 +1 @@\n-a\n+b";
        let rendered = decouple_and_convert_to_hunks_with_lines_numbers(patch, None);
        assert_eq!(rendered, "\n@@ -1 +1 @@\n__new hunk__\n1 +b\n__old hunk__\n-a");
    }

    #[test]
    fn extraction_selects_the_requested_range_with_its_removed_pair() {
        let patch = "@@ -1,3 +1,3 @@\n one\n-two\n+2\n three\n";
        let selection = HunkSelection::new("a.py", "2", "2", "right");
        let (rendered, selected) = extract_hunk_lines_from_patch(patch, &selection);
        assert_eq!(selected, "-two\n+2");
        assert!(rendered.starts_with("\n\n## File: 'a.py'\n\n\n@@ -1,3 +1,3 @@\n"));
    }

    #[test]
    fn extraction_of_an_unknown_side_selects_nothing() {
        let patch = "@@ -1,3 +1,3 @@\n one\n-two\n+2\n three\n";
        let selection = HunkSelection::new("a.py", "1", "3", "");
        let (_, selected) = extract_hunk_lines_from_patch(patch, &selection);
        assert_eq!(selected, "");
    }

    #[test]
    fn an_unparsable_start_reads_as_minus_one() {
        // Python warns, then uses -1, which is still `<= line_end`, so the tail is selected.
        let patch = "@@ -1,3 +1,3 @@\n one\n-two\n+2\n three\n";
        let selection = HunkSelection::new("a.py", "left-ish", "2", "right");
        let (_, selected) = extract_hunk_lines_from_patch(patch, &selection);
        assert_eq!(selected, " one\n-two\n+2");
    }

    #[test]
    fn unreadable_notice_matches_python_text() {
        let notice = unreadable_file_notice(&file("a.py", "", EditType::Modified));
        assert_eq!(
            notice,
            "\n\n## File: 'a.py'\n\n> **This file could not be read.** PR-Agent failed to fetch its contents, so no diff is available and nothing in it was reviewed. Do not assume this file is correct, unchanged, or free of issues: flag it for manual review.\n"
        );
    }
}
