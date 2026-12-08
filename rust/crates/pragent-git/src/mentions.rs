//! Neutralising `@` mentions so a published comment cannot ping people.
//!
//! The Python implementation (`pr_agent/algo/mentions/`) parses Markdown to skip code spans, code
//! fences, HTML blocks and autolinks before inserting a zero-width space after each `@`. This is
//! a smaller version of the same rule: it tracks fenced code blocks and inline code spans, and
//! treats everything else as prose.
//!
//! It never neutralises *less* than Python in code (which is what a reader copies), and the
//! remaining differences — HTML blocks, entity spellings such as `&#64;`, and autolink extents —
//! are documented in the PR body rather than guessed at. Inserting one extra zero-width space is
//! always safe, because it only weakens a mention.

/// The character inserted between `@` and a handle.
pub const ZERO_WIDTH_SPACE: char = '\u{200b}';

/// Insert a zero-width space after every `@handle` outside code.
pub fn neutralize_mentions(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mut output = String::with_capacity(text.len() + 16);
    let mut fence: Option<String> = None;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if let Some(marker) = &fence {
            output.push_str(line);
            if trimmed.starts_with(marker.as_str()) {
                fence = None;
            }
            continue;
        }
        if let Some(marker) = fence_marker(trimmed) {
            output.push_str(line);
            fence = Some(marker);
            continue;
        }
        output.push_str(&neutralize_line(line));
    }
    output
}

/// The fence marker a line opens, when it opens one.
fn fence_marker(trimmed: &str) -> Option<String> {
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = trimmed.chars().take_while(|character| *character == first).count();
    if count < 3 {
        return None;
    }
    Some(first.to_string().repeat(count))
}

/// Neutralise the mentions of one non-fenced line, copying inline code spans verbatim.
fn neutralize_line(line: &str) -> String {
    let characters: Vec<char> = line.chars().collect();
    let mut output = String::with_capacity(line.len() + 8);
    let mut index = 0_usize;

    while index < characters.len() {
        if characters[index] == '`' {
            let run = characters[index..].iter().take_while(|c| **c == '`').count();
            match closing_run(&characters, index + run, run) {
                // A code span runs to the matching run and is copied untouched, backticks included.
                Some(closing) => {
                    let span_end = closing_span_end(&characters, closing, run);
                    output.extend(&characters[index..span_end]);
                    index = span_end;
                }
                None => {
                    output.extend(&characters[index..index + run]);
                    index += run;
                }
            }
            continue;
        }
        if characters[index] == '@' && starts_handle(&characters, index + 1) && is_mention_start(&characters, index) {
            output.push('@');
            output.push(ZERO_WIDTH_SPACE);
            index += 1;
            continue;
        }
        output.push(characters[index]);
        index += 1;
    }
    output
}

/// Index of the next backtick run of exactly `run` length, if any.
fn closing_run(characters: &[char], from: usize, run: usize) -> Option<usize> {
    let mut index = from;
    while index < characters.len() {
        if characters[index] != '`' {
            index += 1;
            continue;
        }
        let length = characters[index..].iter().take_while(|c| **c == '`').count();
        if length == run {
            return Some(index);
        }
        index += length;
    }
    None
}

/// Index just past a closing run of `run` backticks starting at `from`.
fn closing_span_end(characters: &[char], from: usize, run: usize) -> usize {
    (from + run).min(characters.len())
}

/// Whether the mention is preceded by an ASCII boundary, mirroring Python's `(?<![A-Za-z0-9_])`.
fn is_mention_start(characters: &[char], at: usize) -> bool {
    match at.checked_sub(1).and_then(|previous| characters.get(previous)) {
        None => true,
        Some(character) => !(character.is_ascii_alphanumeric() || *character == '_'),
    }
}

/// Whether a handle starts at `at`, mirroring Python's `[\w-]` handle start.
fn starts_handle(characters: &[char], at: usize) -> bool {
    characters
        .get(at)
        .is_some_and(|character| character.is_ascii_alphanumeric() || *character == '_' || *character == '-')
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn a_plain_mention_is_broken() {
        assert_eq!(neutralize_mentions("thanks @octocat"), "thanks @\u{200b}octocat");
    }

    #[test]
    fn an_email_is_not_a_mention() {
        assert_eq!(neutralize_mentions("mail dev@example.com"), "mail dev@example.com");
    }

    #[test]
    fn an_inline_code_span_is_untouched() {
        let text = "see `@octocat` and @octocat";
        assert_eq!(neutralize_mentions(text), "see `@octocat` and @\u{200b}octocat");
    }

    #[test]
    fn a_fenced_block_is_untouched() {
        let text = "```\n@octocat\n```\n@octocat";
        assert_eq!(neutralize_mentions(text), "```\n@octocat\n```\n@\u{200b}octocat");
    }

    #[test]
    fn an_unterminated_fence_swallows_the_rest() {
        let text = "~~~\n@octocat";
        assert_eq!(neutralize_mentions(text), text);
    }

    #[test]
    fn empty_text_stays_empty() {
        assert_eq!(neutralize_mentions(""), "");
    }
}
