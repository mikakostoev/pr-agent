//! Small Markdown helpers used when a command wraps or rewrites model output.
//!
//! Ported from `pr_agent/algo/utils.py` (`_get_fence`, `get_suggestion_fence`,
//! `replace_code_tags`) and `pr_agent/algo/code_fence.py` (`strip_wrapping_code_fence`). Each one
//! scans by hand rather than with a regex: the run lengths decide the answer, and a hand-written
//! scan cannot backtrack.

/// The shortest fence (minimum 3) that does not appear in `content`, preferring tildes when they
/// are shorter.
#[must_use]
pub fn get_fence(content: &str) -> String {
    let backtick_len = longest_run(content, '`').max(2) + 1;
    let tilde_len = longest_run(content, '~').max(2) + 1;
    if tilde_len < backtick_len {
        "~".repeat(tilde_len)
    } else {
        "`".repeat(backtick_len)
    }
}

/// The backtick fence (minimum 3) for a ```` ```suggestion ```` block around `code`.
///
/// Never switches to tildes: suggestion blocks are written, and matched by the providers, with
/// backticks.
#[must_use]
pub fn get_suggestion_fence(code: &str) -> String {
    "`".repeat((longest_run(code, '`') + 1).max(3))
}

/// Turn backtick code spans into `<code>` elements after HTML-escaping the text.
///
/// As in Markdown, a span opens with a run of backticks and closes at the next run of the same
/// length, so ``a`b`` keeps its inner backtick. A run with no matching closer stays a literal
/// backtick instead of turning the rest of the text into code.
#[must_use]
pub fn replace_code_tags(text: &str) -> String {
    let escaped = html_escape(text);
    let runs = backtick_runs(&escaped);
    let mut parts: Vec<&str> = Vec::new();
    let mut position = 0usize;
    let mut index = 0usize;
    while index < runs.len() {
        let opener = runs[index];
        let closer_index = (index + 1..runs.len()).find(|candidate| runs[*candidate].1 == opener.1);
        let Some(closer_index) = closer_index else {
            index += 1;
            continue;
        };
        let closer = runs[closer_index];
        parts.push(&escaped[position..opener.0]);
        parts.push("<code>");
        parts.push(&escaped[opener.0 + opener.1..closer.0]);
        parts.push("</code>");
        position = closer.0 + closer.1;
        index = closer_index + 1;
    }
    parts.push(&escaped[position..]);
    parts.concat()
}

/// Remove a fence that wraps a whole answer, leaving the content untouched.
///
/// Idempotent, and a closing fence must use the opening character and be at least as long as it
/// (CommonMark), so a shorter line inside a longer wrapper stays content.
#[must_use]
pub fn strip_wrapping_code_fence(text: &str) -> String {
    let lines: Vec<&str> = text.split('\n').collect();
    let first = lines.first().map_or("", |line| line.trim());
    let opening = opening_fence_run(first);
    let (opening_fence, body) = match (opening, lines.len()) {
        (Some(fence), length) if length >= 2 => (Some(fence), &lines[1..]),
        _ => (None, &lines[..]),
    };
    let Some(last) = body.last() else {
        return text.to_string();
    };
    let trimmed = last.trim();
    let Some(closing) = closing_fence_run(trimmed) else {
        return text.to_string();
    };
    if let Some(opening) = opening_fence
        && (closing.chars().next() != opening.chars().next() || closing.len() < opening.len())
    {
        return text.to_string();
    }
    let fence_char = opening_fence
        .or(Some(closing))
        .and_then(|fence| fence.chars().next())
        .unwrap_or('`');
    let body = body[..body.len() - 1].join("\n");
    // With an opening fence consumed, the trailing fence closes the wrapper. Without one it
    // closes it only when the body has no unterminated block of the same character; otherwise
    // it closes that inner block and the whole text is kept verbatim.
    if opening_fence.is_some() || !has_unterminated_fence(&body, fence_char) {
        return body;
    }
    text.to_string()
}

/// Track open/close state so a shorter fence inside a longer block stays content.
fn has_unterminated_fence(body: &str, fence_char: char) -> bool {
    let mut active: Option<&str> = None;
    for line in body.split('\n') {
        let stripped = line.trim();
        match active {
            None => {
                if let Some(fence) = opening_fence_run(stripped)
                    && fence.starts_with(fence_char)
                {
                    active = Some(fence);
                }
            }
            Some(current) => {
                if let Some(candidate) = closing_fence_run(stripped)
                    && candidate.chars().next() == current.chars().next()
                    && candidate.len() >= current.len()
                {
                    active = None;
                }
            }
        }
    }
    active.is_some()
}

/// Python's `_OPEN_FENCE_RE`: a fence at the start of the line, with an info string allowed.
fn opening_fence_run(line: &str) -> Option<&str> {
    let first = line.chars().next().filter(|character| matches!(character, '`' | '~'))?;
    let run = line.chars().take_while(|character| *character == first).count();
    (run >= 3).then(|| &line[..run])
}

/// Python's `_CLOSING_FENCE_RE`: a bare fence and nothing else.
fn closing_fence_run(line: &str) -> Option<&str> {
    let fence = opening_fence_run(line)?;
    (fence.len() == line.len()).then_some(fence)
}

fn longest_run(text: &str, character: char) -> usize {
    let mut longest = 0usize;
    let mut current = 0usize;
    for candidate in text.chars() {
        if candidate == character {
            current += 1;
            longest = longest.max(current);
        } else {
            current = 0;
        }
    }
    longest
}

/// Every run of backticks as `(offset, length)`.
fn backtick_runs(text: &str) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut offset = 0usize;
    let bytes = text.as_bytes();
    while offset < bytes.len() {
        if bytes[offset] == b'`' {
            let length = bytes[offset..].iter().take_while(|byte| **byte == b'`').count();
            runs.push((offset, length));
            offset += length;
        } else {
            offset += 1;
        }
    }
    runs
}

/// Python's `html.escape(text)` with `quote=True`.
fn html_escape(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&#x27;"),
            other => escaped.push(other),
        }
    }
    escaped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fence_grows_past_the_longest_run() {
        assert_eq!(get_fence("plain"), "```");
        // Python starts from two characters, so a run of three backticks and no tildes gives a
        // three-tilde fence: the tildes are shorter and also cannot appear in the content.
        assert_eq!(get_fence("a ``` b"), "~~~");
        assert_eq!(get_fence("a ```` b"), "~~~");
        assert_eq!(get_fence("a ``` and ~~~ b"), "````");
    }

    #[test]
    fn suggestion_fence_is_always_backticks() {
        assert_eq!(get_suggestion_fence("plain"), "```");
        assert_eq!(get_suggestion_fence("a ``` b"), "````");
        assert_eq!(get_suggestion_fence("a ~~~~ b"), "```");
    }

    #[test]
    fn code_spans_close_on_a_run_of_the_same_length() {
        assert_eq!(replace_code_tags("a `b` c"), "a <code>b</code> c");
        assert_eq!(replace_code_tags("a `b"), "a `b");
        assert_eq!(replace_code_tags("<b> `x`"), "&lt;b&gt; <code>x</code>");
    }

    #[test]
    fn wrapping_fence_is_removed_once() {
        assert_eq!(strip_wrapping_code_fence("```\nhello\n```"), "hello");
        assert_eq!(strip_wrapping_code_fence("hello"), "hello");
        // A trailing fence with an info string is content, not a wrapper closer.
        assert_eq!(
            strip_wrapping_code_fence("```\nhello\n```python"),
            "```\nhello\n```python"
        );
    }
}
