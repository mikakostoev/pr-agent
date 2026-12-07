//! Model-output YAML repair, ported from `pr_agent/algo/utils.py`.
//!
//! Two entry points mirror the Python pair:
//!
//! * [`load_yaml`] is the one commands call: it strips the wrapper a model put around its
//!   answer, sanitizes illegal control characters and returns `{}` where Python returned
//!   `None`, unless [`LoadYamlOptions::preserve_null`] asks for the null back.
//! * [`try_fix_yaml`] is the repair pipeline itself: it returns `None` where every fallback
//!   failed, exactly like Python, so a caller can tell "the model answered `null`" from "nothing
//!   parsed".
//!
//! Values are [`serde_json::Value`] because that is the shape the settings snapshot, the prompt
//! variables and the command handlers already use.
//!
//! ## Known divergence from PyYAML
//!
//! Parsing uses `yaml-rust2`, so implicit scalar resolution follows the YAML 1.2 core schema.
//! PyYAML 1.1 additionally resolves `yes`/`no`/`on`/`off`/`y`/`n` to booleans, `0755` to octal,
//! `1:30` to sexagesimal and `2024-01-02` to a `datetime.date`. Such a scalar stays a string
//! here. Quoted scalars, which the prompts rely on, resolve identically in both.
//!
//! [`embedded_labelled_block`] also tracks fence nesting with a line scan instead of scanning
//! YAML tokens the way Python does, so a fence line inside a multi-line scalar that is exactly
//! as long as the opener would end the block one iteration early.

use serde_json::{Map, Value};
use yaml_rust2::{Yaml, YamlLoader};

/// Python's `keys_yaml` list: the keys whose unquoted value the first fallback turns into a
/// block scalar.
const KEYS_YAML: [&str; 8] = [
    "relevant line:",
    "suggestion content:",
    "relevant file:",
    "existing code:",
    "improved code:",
    "label:",
    "why:",
    "suggestion_summary:",
];

/// A model answer that named a keyword argument the function does not take.
///
/// Python raises `TypeError`; the message is reproduced so a caller logging the failure sees the
/// same text as the Python implementation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum YamlError {
    /// A keyword argument that the mirroring Python function does not accept.
    #[error("{function}() got an unexpected keyword argument '{argument}'")]
    UnexpectedKeywordArgument {
        /// Python function name, for example `try_fix_yaml`.
        function: &'static str,
        /// The rejected argument name.
        argument: String,
    },
}

/// Options for [`load_yaml`], mirroring `load_yaml`'s keyword arguments.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadYamlOptions {
    /// Extra keys the first repair fallback turns into block scalars.
    pub keys_fix_yaml: Vec<String>,
    /// Start key for the snippet-extraction fallback.
    pub first_key: String,
    /// Inner key that bounds the snippet-extraction fallback.
    pub last_key: String,
    /// Return `null` instead of `{}` when the model answered null.
    pub preserve_null: bool,
    /// Keep the response text out of the log lines, for large or sensitive answers.
    pub suppress_diagnostics: bool,
}

impl LoadYamlOptions {
    /// Build options from Python-style keyword pairs.
    ///
    /// Only the arguments the Python function accepts are valid; anything else is the same
    /// `TypeError` Python raises, which keeps a dynamic caller from silently losing a setting.
    pub fn from_keywords(pairs: &[(&str, Value)]) -> Result<Self, YamlError> {
        let mut options = Self::default();
        for (name, value) in pairs {
            match *name {
                "keys_fix_yaml" => options.keys_fix_yaml = string_list(value),
                "first_key" => options.first_key = string_value(value),
                "last_key" => options.last_key = string_value(value),
                "preserve_null" => options.preserve_null = value.as_bool().unwrap_or(false),
                "suppress_diagnostics" => options.suppress_diagnostics = value.as_bool().unwrap_or(false),
                other => return Err(unexpected_argument("load_yaml", other)),
            }
        }
        Ok(options)
    }
}

/// Options for [`try_fix_yaml`].
///
/// It deliberately has no `preserve_null` field: Python's `try_fix_yaml` rejects that keyword,
/// and [`TryFixYamlOptions::from_keywords`] reproduces the rejection.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TryFixYamlOptions {
    /// Extra keys the first fallback turns into block scalars.
    pub keys_fix_yaml: Vec<String>,
    /// Start key for the snippet-extraction fallback.
    pub first_key: String,
    /// Inner key that bounds the snippet-extraction fallback.
    pub last_key: String,
    /// Keep the response text out of the log lines.
    pub suppress_diagnostics: bool,
}

impl TryFixYamlOptions {
    /// Build options from Python-style keyword pairs, rejecting arguments Python rejects.
    pub fn from_keywords(pairs: &[(&str, Value)]) -> Result<Self, YamlError> {
        let mut options = Self::default();
        for (name, value) in pairs {
            match *name {
                "keys_fix_yaml" => options.keys_fix_yaml = string_list(value),
                "first_key" => options.first_key = string_value(value),
                "last_key" => options.last_key = string_value(value),
                "suppress_diagnostics" => options.suppress_diagnostics = value.as_bool().unwrap_or(false),
                other => return Err(unexpected_argument("try_fix_yaml", other)),
            }
        }
        Ok(options)
    }

    fn keys_yaml(&self) -> impl Iterator<Item = &str> {
        KEYS_YAML
            .iter()
            .copied()
            .chain(self.keys_fix_yaml.iter().map(String::as_str))
    }
}

fn unexpected_argument(function: &'static str, argument: &str) -> YamlError {
    YamlError::UnexpectedKeywordArgument {
        function,
        argument: argument.to_string(),
    }
}

fn string_value(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

fn string_list(value: &Value) -> Vec<String> {
    match value {
        Value::Array(items) => items.iter().map(string_value).collect(),
        Value::Null => Vec::new(),
        other => vec![string_value(other)],
    }
}

/// Parse a model answer, normalizing YAML null to `{}` unless preservation is requested.
///
/// Never fails: Python logs and returns `{}`, and a command that has to distinguish the two
/// checks whether the result is empty.
pub fn load_yaml(response_text: &str) -> Value {
    load_yaml_with(response_text, &LoadYamlOptions::default())
}

/// [`load_yaml`] with explicit options.
pub fn load_yaml_with(response_text: &str, options: &LoadYamlOptions) -> Value {
    let original = response_text;
    let stripped = response_text.trim_matches('\n');

    // Strip the opening fence only when it carries a complete info string, so a key such as
    // `yml_config` is not truncated to `_config`.
    let opening_fence = opening_fence(stripped);
    let body = match opening_fence {
        Some((_, rest)) => rest.to_string(),
        None => strip_bare_yaml_label(stripped),
    };
    let mut body = body.trim_end().to_string();
    let fence = opening_fence.map_or_else(|| "```".to_string(), |(fence, _)| fence.to_string());
    body = drop_sign_off_after_wrapper_fence(&body, &fence);
    body = match opening_fence {
        Some((fence, _)) => strip_trailing_fence(&body, fence),
        None => strip_bare_trailing_fence(&body),
    };
    body = sanitize_yaml_control_chars(&body, true);
    let original_sanitized = sanitize_yaml_control_chars(original, false);

    // A null document is not a parse failure in Python: `yaml.safe_load` returns None, the repair
    // pipeline is skipped, and the null is normalized afterwards. A document that predates
    // preprocessing is likewise treated as a failure rather than as the model's answer.
    let parsed = if !original.trim().is_empty() && body.trim().is_empty() {
        Parsed::Failed
    } else {
        match parse_yaml_document(&body) {
            Ok(Value::Null) => Parsed::NullDocument,
            Ok(value) => Parsed::Value(value),
            Err(error) => {
                tracing::warn!(%error, "initial failure to parse AI prediction");
                // The fence stripping above is anchored at the start of the response, so a
                // labelled block that sits mid-text (after an explanatory code example) is
                // extracted directly before the repair pipeline sees it.
                match embedded_labelled_block(&body) {
                    Some(block) => match parse_yaml_document(&block) {
                        Ok(value) => Parsed::Value(value),
                        Err(_) => Parsed::Failed,
                    },
                    None => Parsed::Failed,
                }
            }
        }
    };

    let data = match parsed {
        Parsed::Value(value) => Some(value),
        Parsed::NullDocument => None,
        Parsed::Failed => {
            let repaired_body = translate_line_separators(&body);
            let repaired_original = translate_line_separators(&original_sanitized);
            let try_options = TryFixYamlOptions {
                keys_fix_yaml: options.keys_fix_yaml.clone(),
                first_key: options.first_key.clone(),
                last_key: options.last_key.clone(),
                suppress_diagnostics: options.suppress_diagnostics,
            };
            let repaired = try_fix_yaml_inner(&repaired_body, &repaired_original, &try_options);
            if repaired.is_none() && !options.suppress_diagnostics {
                tracing::error!("failed to parse AI prediction after fallbacks");
            }
            repaired
        }
    };

    match data {
        Some(value) => value,
        None if options.preserve_null => Value::Null,
        None => Value::Object(Map::new()),
    }
}

/// What the first parse of a model answer produced.
enum Parsed {
    /// A document with content.
    Value(Value),
    /// An empty document, which PyYAML reports as `None` rather than as an error.
    NullDocument,
    /// Nothing parsed, so the repair pipeline runs.
    Failed,
}

/// Repair a model answer that `yaml.safe_load` rejected, mirroring `try_fix_yaml`.
///
/// Returns `None` when every fallback failed, which is what Python returns.
pub fn try_fix_yaml(response_text: &str) -> Option<Value> {
    try_fix_yaml_with(response_text, &TryFixYamlOptions::default())
}

/// [`try_fix_yaml`] with explicit options.
pub fn try_fix_yaml_with(response_text: &str, options: &TryFixYamlOptions) -> Option<Value> {
    try_fix_yaml_inner(response_text, "", options)
}

fn try_fix_yaml_inner(response_text: &str, response_text_original: &str, options: &TryFixYamlOptions) -> Option<Value> {
    let response_text_lines: Vec<&str> = response_text.split('\n').collect();
    let keys_yaml: Vec<&str> = options.keys_yaml().collect();
    let mut state = ParseState {
        response_text: response_text.to_string(),
        failed_original_parse: false,
    };

    // First fallback: turn an unquoted `relevant line: ...` into a block scalar.
    let mut lines: Vec<String> = response_text_lines.iter().map(|line| (*line).to_string()).collect();
    for line in &mut lines {
        for key in &keys_yaml {
            if line.contains(key) && !line.contains('|') {
                *line = line.replace(key, &format!("{key} |\n        "));
            }
        }
    }
    if let Some(data) = recover(&mut state, &lines.join("\n")) {
        return Some(data);
    }

    // Fallback 1.5: a block scalar whose indentation decreases later (`|` -> `|2`), then a
    // standalone `}` inside a block scalar is indented so it stops closing the mapping early.
    let pipe_fixed = response_text.replace("|\n", "|2\n");
    if let Some(data) = recover(&mut state, &pipe_fixed) {
        return Some(data);
    }
    let mut lines: Vec<String> = pipe_fixed.split('\n').map(str::to_string).collect();
    let mut index = 0;
    while index < lines.len() {
        if leading_spaces(&lines[index]) == 2 && !lines[index].contains("|2") && lines[index].contains('}') {
            let standalone_brace = lines[index].trim() == "}";
            let should_indent = !standalone_brace || closes_earlier_opening_brace(&lines, index);
            lines[index] = if should_indent {
                format!("    {}", lines[index].trim_start())
            } else {
                String::new()
            };
        }
        index += 1;
    }
    if let Some(data) = recover(&mut state, &lines.join("\n")) {
        return Some(data);
    }

    // Second fallback: extract only the fenced block, from the first opening fence to the
    // matching close, from the repaired text and then from the untouched original.
    let joined = lines.join("\n");
    let snippet = extract_fenced_snippet(&joined).or_else(|| extract_fenced_snippet(response_text_original));
    if let Some(snippet) = snippet
        && let Some(data) = recover(&mut state, &snippet)
    {
        return Some(data);
    }

    // A preceding code example can make the generic fence match start at its closing fence;
    // retry the final explicitly labelled YAML block in that case.
    if response_text_original.trim_end().ends_with("```")
        && let Some(fence_start) = last_labelled_yaml_fence_end(response_text_original)
        && let Some(close) = response_text_original.rfind("```")
        && close > fence_start
    {
        let snippet_text = response_text_original[fence_start..close].trim_end();
        if let Some(data) = recover(&mut state, snippet_text)
            && !data.as_object().is_none_or(Map::is_empty)
        {
            return Some(data);
        }
    }

    // Third fallback: remove leading and trailing curly brackets.
    let stripped = response_text.trim();
    let stripped = stripped.strip_prefix('{').unwrap_or(stripped);
    let stripped = stripped.strip_suffix('}').unwrap_or(stripped);
    if let Some(data) = recover(&mut state, stripped.trim_end_matches([':', '\n'])) {
        return Some(data);
    }

    // Fourth fallback: extract the snippet bounded by `first_key` and `last_key`.
    if !options.first_key.is_empty()
        && !options.last_key.is_empty()
        && let Some(data) = recover(&mut state, &keyed_snippet(response_text, options))
    {
        return Some(data);
    }

    // Fifth fallback: drop a leading `+` the model copied from a diff.
    let mut lines: Vec<String> = response_text_lines.iter().map(|line| (*line).to_string()).collect();
    for line in &mut lines {
        if let Some(rest) = line.strip_prefix('+') {
            *line = format!(" {rest}");
        }
    }
    if let Some(data) = recover(&mut state, &lines.join("\n")) {
        return Some(data);
    }

    // Fallback 5.5: normalize diff-style removal markers inside list items.
    let mut lines: Vec<String> = response_text_lines.iter().map(|line| (*line).to_string()).collect();
    let mut modified = false;
    for line in &mut lines {
        if let Some(rest) = line.strip_prefix('+') {
            *line = format!(" {rest}");
            modified = true;
        }
    }
    for line in &mut lines {
        let Some(cleaned) = normalize_removal_marker(line) else {
            continue;
        };
        *line = cleaned;
        modified = true;
    }
    if modified && let Some(data) = recover(&mut state, &lines.join("\n")) {
        return Some(data);
    }

    // Sixth fallback: replace tabs with spaces.
    if response_text.contains('\t')
        && let Some(data) = recover(&mut state, &response_text.replace('\t', "    "))
    {
        return Some(data);
    }

    // Seventh fallback: indent code-block sections.
    let indented = indent_code_sections(response_text, &keys_yaml);
    if let Some(data) = recover(&mut state, &indented) {
        return Some(data);
    }

    // Eighth fallback: remove stray pipe characters at the start.
    if let Some(data) = recover(&mut state, response_text.trim_start_matches(['|', '\n'])) {
        return Some(data);
    }

    // Ninth fallback: re-decode text a model returned with the wrong encoding.
    for encoding in [Encoding::Latin1, Encoding::Utf16] {
        if let Some(repaired) = encoding.decode_as_utf8(response_text)
            && let Some(data) = recover(&mut state, &repaired)
        {
            return Some(data);
        }
    }

    None
}

/// Bounded parse memo, mirroring Python's `failed_original_parse` short circuit.
struct ParseState {
    response_text: String,
    failed_original_parse: bool,
}

impl ParseState {
    /// `yaml.safe_load`, remembering that the untouched response already failed to parse.
    fn parse(&mut self, candidate: &str) -> Result<Value, String> {
        if candidate == self.response_text && self.failed_original_parse {
            return Ok(Value::Null);
        }
        match parse_yaml_document(candidate) {
            Ok(value) => Ok(value),
            Err(error) => {
                if candidate == self.response_text {
                    self.failed_original_parse = true;
                }
                Err(error)
            }
        }
    }
}

/// Python's `_try_recovery`: treat a null document as a failed repair, keep other falsy values.
fn recover(state: &mut ParseState, candidate: &str) -> Option<Value> {
    match state.parse(candidate) {
        Ok(value) if !value.is_null() => {
            tracing::info!("successfully parsed AI prediction after a repair fallback");
            Some(value)
        }
        _ => None,
    }
}

/// Python's `_re.search(r'^[A-Za-z_][A-Za-z0-9_]*:(\s|$)', ...)`: a plain key at line start.
fn starts_with_mapping_key(line: &str) -> bool {
    let mut characters = line.chars();
    match characters.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {}
        _ => return false,
    }
    for character in characters {
        if character == ':' {
            return true;
        }
        if !(character.is_ascii_alphanumeric() || character == '_') {
            return false;
        }
    }
    false
}

fn leading_spaces(line: &str) -> usize {
    line.len() - line.trim_start_matches(' ').len()
}

/// Whether a standalone `}` at `index` closes a block scalar opened at the same indentation.
fn closes_earlier_opening_brace(lines: &[String], index: usize) -> bool {
    let indent = leading_spaces(&lines[index]);
    let mut block_scalar_lines: Vec<&str> = Vec::new();
    for previous in lines[..index].iter().rev() {
        if previous.trim().is_empty() {
            block_scalar_lines.push(previous);
            continue;
        }
        let previous_space = leading_spaces(previous);
        if previous_space < indent {
            break;
        }
        if previous_space == indent {
            if ends_with_block_scalar_opener(previous) {
                let block_scalar: String = block_scalar_lines.iter().rev().copied().collect::<Vec<_>>().join("\n");
                return block_scalar.contains('{') || block_scalar.contains('}');
            }
            break;
        }
        block_scalar_lines.push(previous);
    }
    false
}

/// Python's `re.search(r':\s*\|[0-9+-]*\s*$', line)`.
fn ends_with_block_scalar_opener(line: &str) -> bool {
    let trimmed = line.trim_end();
    let Some(position) = trimmed.rfind(':') else {
        return false;
    };
    let rest = trimmed[position + 1..].trim_start();
    let mut characters = rest.chars();
    if characters.next() != Some('|') {
        return false;
    }
    characters.all(|character| character.is_ascii_digit() || matches!(character, '+' | '-'))
}

/// Fallback 5.5: turn a diff "removed" marker into list content, leaving real list items alone.
fn normalize_removal_marker(line: &str) -> Option<String> {
    let remainder = line.strip_prefix('-')?;
    if line.starts_with("- ")
        && let Some(second) = remainder.chars().nth(1)
        && !matches!(second, ' ' | '\t' | '+' | '-')
    {
        return None;
    }
    let mut cleaned = remainder;
    while let Some(rest) = cleaned.strip_prefix(['+', '-']) {
        cleaned = rest;
    }
    let cleaned = match cleaned.chars().next() {
        Some(character) if !matches!(character, ' ' | '\t') => format!(" {cleaned}"),
        _ => cleaned.to_string(),
    };
    (cleaned != line).then_some(cleaned)
}

/// Fourth fallback: the text between `first_key` and the blank line after `last_key`.
fn keyed_snippet(response_text: &str, options: &TryFixYamlOptions) -> String {
    let first = format!("{}:", options.first_key);
    let last = format!("{}:", options.last_key);
    let start = response_text
        .find(&format!("\n{first}"))
        .or_else(|| response_text.find(&first))
        .unwrap_or(0);
    let Some(last_code) = response_text.rfind(&last) else {
        return String::new();
    };
    let end = response_text[last_code..]
        .find("\n\n")
        .map_or(response_text.len(), |offset| last_code + offset);
    let mut snippet = response_text[start.min(end)..end].trim().to_string();
    for fence in ["\n```yaml", "\n```yml"] {
        if snippet.to_lowercase().ends_with(fence) {
            snippet.truncate(snippet.len() - fence.len());
            break;
        }
    }
    snippet.trim_matches('`').trim().to_string()
}

/// Seventh fallback: indent code-block sections the model left unindented.
///
/// Each line's decision depends only on itself and the section state, so the result is built as a
/// new vector rather than mutating the input in place.
fn indent_code_sections(response_text: &str, keys_yaml: &[&str]) -> String {
    let improve_sections = ["existing_code:", "improved_code:", "response:", "why:"];
    let describe_sections = ["description:", "title:", "changes_diagram:", "pr_files:", "pr_ticket:"];
    let mut in_section = false;
    let mut lines: Vec<String> = Vec::new();
    for line in response_text.split('\n') {
        let line_stripped = line.trim_end();
        if improve_sections
            .iter()
            .chain(describe_sections.iter())
            .any(|key| line_stripped.contains(key))
        {
            in_section = true;
            lines.push(line.to_string());
        } else if line_stripped.ends_with(": |")
            || line_stripped.ends_with(": |-")
            || line_stripped.ends_with(": |2")
            || keys_yaml.iter().any(|key| line_stripped.ends_with(key))
        {
            in_section = false;
            lines.push(line.to_string());
        } else if in_section {
            lines.push(format!("    {line}"));
        } else {
            lines.push(line.to_string());
        }
    }
    lines.join("\n").replace(" |\n", " |2\n")
}

#[derive(Debug, Clone, Copy)]
enum Encoding {
    Latin1,
    Utf16,
}

impl Encoding {
    /// Python's `text.encode(encoding).decode("utf-8")`, or `None` when it cannot round-trip.
    fn decode_as_utf8(self, text: &str) -> Option<String> {
        let bytes = match self {
            Encoding::Latin1 => {
                let mut bytes = Vec::with_capacity(text.len());
                for character in text.chars() {
                    let code = u32::from(character);
                    if code > 0xFF {
                        return None;
                    }
                    bytes.push(u8::try_from(code).ok()?);
                }
                bytes
            }
            Encoding::Utf16 => {
                let mut bytes = vec![0xFF, 0xFE];
                for unit in text.encode_utf16() {
                    bytes.extend_from_slice(&unit.to_le_bytes());
                }
                bytes
            }
        };
        String::from_utf8(bytes).ok()
    }
}

/// Strip control characters that can never be part of valid YAML.
///
/// The `0x80..=0x9f` range is deliberately preserved: the latin-1 fallback needs those bytes
/// intact to repair mojibake.
pub fn sanitize_yaml_control_chars(text: &str, log: bool) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mut sanitized = String::with_capacity(text.len());
    let mut removed = 0usize;
    for character in text.chars() {
        let code = u32::from(character);
        let illegal = code <= 0x08 || code == 0x0B || code == 0x0C || (0x0E..=0x1F).contains(&code) || code == 0x7F;
        if illegal {
            removed += 1;
        } else {
            sanitized.push(character);
        }
    }
    if removed > 0 && log {
        tracing::warn!(removed, "removed illegal control characters from AI prediction");
    }
    sanitized
}

/// Drop a closing remark the model added after the wrapper's closing fence.
///
/// The prompts ask for YAML "and nothing else", but the model sometimes signs off anyway; that
/// either leaves the document unparseable or, for a single block scalar, parses the fence and
/// the remark into the value.
pub fn drop_sign_off_after_wrapper_fence(text: &str, fence: &str) -> String {
    let lines: Vec<&str> = text.split('\n').collect();
    let fence_char = fence.chars().next().unwrap_or('`');
    for index in (0..lines.len()).rev() {
        let line = lines[index].trim_end();
        if !line.starts_with(fence) || !line.chars().all(|character| character == fence_char) {
            continue;
        }
        let tail = lines[index + 1..].join("\n");
        if tail.trim().is_empty() || looks_like_more_answer(&tail) {
            return text.to_string();
        }
        let candidate = lines[..index].join("\n");
        if parse_yaml_document(&candidate).is_ok_and(|value| value.is_object()) {
            return candidate;
        }
        return text.to_string();
    }
    text.to_string()
}

/// Whether the text after the fence is more of the answer rather than a sign-off.
///
/// Two signals, because each alone has a blind spot: a tail that parses as a mapping or a list
/// is structured, while a tail that continues into prose does not parse at all and is only
/// recognisable from the shape of its first line.
fn looks_like_more_answer(tail: &str) -> bool {
    let first_line = tail.split('\n').find(|line| !line.trim().is_empty()).unwrap_or("");
    if starts_with_mapping_key(first_line) {
        return true;
    }
    parse_yaml_document(tail).is_ok_and(|value| value.is_object() || value.is_array())
}

/// The opening fence and the text that follows it, matching Python's anchored regex.
///
/// The label and the blanks after it are one optional group: two separate blank runs would let
/// the engine try every way of splitting a long run of blanks when the fence is not followed by
/// a line break.
fn opening_fence(text: &str) -> Option<(&str, &str)> {
    let bytes = text.as_bytes();
    let fence_char = *bytes.first().filter(|byte| matches!(byte, b'`' | b'~'))?;
    let run = bytes.iter().take_while(|byte| **byte == fence_char).count();
    if run < 3 {
        return None;
    }
    let mut offset = skip_blanks(bytes, run);
    if text[offset..].len() >= 4 && text[offset..offset + 4].eq_ignore_ascii_case("yaml") {
        offset = skip_blanks(bytes, offset + 4);
    } else if text[offset..].len() >= 3 && text[offset..offset + 3].eq_ignore_ascii_case("yml") {
        offset = skip_blanks(bytes, offset + 3);
    }
    let rest = &text[offset..];
    if rest.starts_with('\n') || rest.starts_with("\r\n") {
        Some((&text[..run], rest))
    } else {
        None
    }
}

/// Python's `re.sub` that removes an unfenced `yaml` label line, and only a whole line.
fn strip_bare_yaml_label(text: &str) -> String {
    let Some(rest) = text.strip_prefix("yaml") else {
        return text.to_string();
    };
    let trimmed = rest.trim_start_matches([' ', '\t']);
    if let Some(after) = trimmed.strip_prefix("\r\n").or_else(|| trimmed.strip_prefix('\n')) {
        return after.to_string();
    }
    if trimmed.is_empty() {
        String::new()
    } else {
        text.to_string()
    }
}

/// Remove the wrapper's closing fence, which Python matches anchored at the end of the text.
fn strip_trailing_fence(text: &str, fence: &str) -> String {
    let fence_char = fence.chars().next().unwrap_or('`');
    match text.rsplit_once('\n') {
        // The line break in front of the fence stays: Python's `re.sub` removes the fence only.
        Some((head, last)) if is_fence_line(last, fence, fence_char) => format!("{head}\n"),
        Some(_) => text.to_string(),
        None if is_fence_line(text, fence, fence_char) => String::new(),
        None => text.to_string(),
    }
}

fn is_fence_line(line: &str, fence: &str, fence_char: char) -> bool {
    let trimmed = line.trim_end_matches([' ', '\t']);
    trimmed.starts_with(fence) && trimmed.chars().all(|character| character == fence_char)
}

/// Remove a bare trailing fence line when the answer had no opening fence.
fn strip_bare_trailing_fence(text: &str) -> String {
    match text.rsplit_once('\n') {
        Some((head, last)) if is_bare_fence(last) => format!("{head}\n"),
        Some(_) => text.to_string(),
        None if is_bare_fence(text) => String::new(),
        None => text.to_string(),
    }
}

fn is_bare_fence(line: &str) -> bool {
    let Some(first) = line.chars().next().filter(|character| matches!(character, '`' | '~')) else {
        return false;
    };
    line.len() >= 3 && line.chars().all(|character| character == first)
}

/// Extract the last fenced block that parses as a non-empty mapping.
///
/// A labelled YAML block can sit mid-text, for example after a code example the model included
/// for explanation, where the surrounding prose defeats the anchored stripping above.
fn embedded_labelled_block(text: &str) -> Option<String> {
    let lines: Vec<&str> = text.split('\n').collect();
    let mut last_candidate = None;
    let mut index = 0;
    while index < lines.len() {
        let Some((fence_char, fence_len)) = labelled_fence(lines[index].trim()) else {
            index += 1;
            continue;
        };
        let mut depth = 1usize;
        let mut cursor = index + 1;
        while cursor < lines.len() {
            let stripped = lines[cursor].trim();
            match fence_run(stripped) {
                Some((close_char, close_len)) if close_char == fence_char && close_len >= fence_len => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ if stripped.starts_with(&fence_char.to_string().repeat(fence_len)) => depth += 1,
                _ => {}
            }
            cursor += 1;
        }
        let candidate = lines[index + 1..cursor.min(lines.len())].join("\n");
        if parse_yaml_document(&candidate).is_ok_and(|parsed| !parsed.as_object().is_none_or(Map::is_empty)) {
            last_candidate = Some(candidate);
        }
        index = cursor + 1;
    }
    last_candidate
}

fn fence_run(stripped: &str) -> Option<(char, usize)> {
    let first = stripped
        .chars()
        .next()
        .filter(|character| matches!(character, '`' | '~'))?;
    let run = stripped.chars().take_while(|character| *character == first).count();
    if run < 3 || !stripped[run..].trim().is_empty() {
        return None;
    }
    Some((first, run))
}

fn labelled_fence(stripped: &str) -> Option<(char, usize)> {
    let first = stripped
        .chars()
        .next()
        .filter(|character| matches!(character, '`' | '~'))?;
    let run = stripped.chars().take_while(|character| *character == first).count();
    if run < 3 {
        return None;
    }
    let label = stripped[run..].trim().to_lowercase();
    if label == "yaml" || label == "yml" || label.starts_with("yaml ") || label.starts_with("yml ") {
        Some((first, run))
    } else {
        None
    }
}

/// The end offset of the last ```` ```yaml ```` fence line, for the trailing-fence retry.
fn last_labelled_yaml_fence_end(text: &str) -> Option<usize> {
    let mut offset = 0usize;
    let mut last = None;
    for line in text.split('\n') {
        let stripped = line.trim_start();
        if line.len() - stripped.len() <= 3 {
            for label in ["```yaml", "```yml", "~~~yaml", "~~~yml"] {
                if let Some(head) = stripped.get(..label.len())
                    && head.eq_ignore_ascii_case(label)
                    && stripped[label.len()..]
                        .chars()
                        .all(|character| matches!(character, ' ' | '\t' | '\r'))
                {
                    last = Some(offset + line.len() + 1);
                }
            }
        }
        offset += line.len() + 1;
    }
    last.filter(|end| *end <= text.len())
}

/// Python's snippet regex, resolved to the leftmost then shortest match.
fn extract_fenced_snippet(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    for start in 0..bytes.len() {
        let fence_char = bytes[start];
        if !matches!(fence_char, b'`' | b'~') || (start > 0 && bytes[start - 1] == fence_char) {
            continue;
        }
        let run = bytes[start..].iter().take_while(|byte| **byte == fence_char).count();
        if !(3..=16).contains(&run) {
            continue;
        }
        let mut offset = skip_blanks(bytes, start + run);
        if text[offset..].len() >= 4 && text[offset..offset + 4].eq_ignore_ascii_case("yaml") {
            offset = skip_blanks(bytes, offset + 4);
        } else if text[offset..].len() >= 3 && text[offset..offset + 3].eq_ignore_ascii_case("yml") {
            offset = skip_blanks(bytes, offset + 3);
        }
        if offset < bytes.len() && bytes[offset] == b'\r' {
            offset += 1;
        }
        if offset >= bytes.len() || bytes[offset] != b'\n' {
            continue;
        }
        let body_start = offset + 1;
        let fence = &text[start..start + run];
        let mut search = body_start;
        while let Some(found) = text[search..].find(fence) {
            let end = search + found;
            let after = &text[end + run..];
            if after.starts_with('"') || after.chars().all(char::is_whitespace) {
                return Some(text[body_start..end].to_string());
            }
            search = end + 1;
        }
    }
    None
}

fn skip_blanks(bytes: &[u8], mut offset: usize) -> usize {
    while offset < bytes.len() && matches!(bytes[offset], b' ' | b'\t') {
        offset += 1;
    }
    offset
}

/// Python's `str.maketrans({"\u{2028}": " ", "\u{2029}": " "})`.
fn translate_line_separators(text: &str) -> String {
    text.replace(['\u{2028}', '\u{2029}'], " ")
}

/// Parse one YAML document, refusing a stream with several.
///
/// Two PyYAML behaviours that `yaml-rust2` does not share are applied here, because they decide
/// the value a command publishes:
///
/// * PyYAML's reader rejects non-printable characters, while `yaml-rust2` accepts them. A model
///   answer carrying a stray `\x00` must fail here so the repair pipeline runs, exactly as it does
///   in Python.
/// * PyYAML's clip chomping keeps a block scalar's final line break unless the scalar runs to the
///   end of a source that has no trailing newline.
fn parse_yaml_document(text: &str) -> Result<Value, String> {
    if let Some(character) = text.chars().find(|character| !is_printable(*character)) {
        return Err(format!(
            "unacceptable character: {:?}",
            character.escape_debug().to_string()
        ));
    }
    let documents = YamlLoader::load_from_str(text).map_err(|error| error.to_string())?;
    let mut value = match documents.len() {
        0 => Value::Null,
        1 => convert(documents.into_iter().next().unwrap_or(Yaml::Null)),
        _ => return Err("expected a single document in the stream".to_string()),
    };
    apply_eof_clip_chomping(&mut value, text);
    Ok(value)
}

/// PyYAML's `Reader.NON_PRINTABLE` class.
fn is_printable(character: char) -> bool {
    matches!(character,
        '\u{09}' | '\u{0A}' | '\u{0D}' | '\u{20}'..='\u{7E}' | '\u{85}' | '\u{A0}'..='\u{D7FF}'
        | '\u{E000}'..='\u{FFFD}' | '\u{10000}'..='\u{10FFFF}')
}

/// Drop the final line break a block scalar only keeps when the source had one.
///
/// PyYAML's clip chomping keeps the final line break whenever a line follows the block scalar, and
/// drops it only when the scalar's content runs to the end of the document. The check is a
/// line-indentation scan rather than a YAML scan, so a header inside a quoted string is mistaken
/// for a block scalar; the consequence is only a missing final newline in that case.
fn apply_eof_clip_chomping(value: &mut Value, text: &str) {
    if text.ends_with('\n') || !block_scalar_runs_to_eof(text) {
        return;
    }
    strip_last_trailing_newline(value);
}

/// Whether the last block scalar of `text` runs to the end of the document.
fn block_scalar_runs_to_eof(text: &str) -> bool {
    let lines: Vec<&str> = text.split('\n').collect();
    let Some(header) = lines.iter().rposition(|line| has_block_scalar_header(line)) else {
        return false;
    };
    let header_indent = leading_spaces(lines[header]);
    lines[header + 1..]
        .iter()
        .filter(|line| !line.trim().is_empty())
        .all(|line| leading_spaces(line) > header_indent)
}

/// Whether any line opens a literal or folded block scalar.
fn has_block_scalar_header(line: &str) -> bool {
    let trimmed = line.trim_end();
    if trimmed.trim_start().starts_with('#') {
        return false;
    }
    let body = match trimmed.rfind(':') {
        Some(position) => &trimmed[position + 1..],
        None => trimmed.trim_start().strip_prefix('-').unwrap_or(trimmed.trim_start()),
    }
    .trim_start();
    let mut characters = body.chars();
    match characters.next() {
        Some('|') | Some('>') => {
            characters.all(|character| character.is_ascii_digit() || matches!(character, '+' | '-'))
        }
        _ => false,
    }
}

/// Strip one trailing newline from the last string in document order.
fn strip_last_trailing_newline(value: &mut Value) -> bool {
    match value {
        Value::Array(items) => items.iter_mut().rev().any(strip_last_trailing_newline),
        Value::Object(map) => {
            let mut keys: Vec<String> = map.keys().cloned().collect();
            keys.reverse();
            keys.iter().any(|key| match map.get_mut(key) {
                Some(item) => strip_last_trailing_newline(item),
                None => false,
            })
        }
        Value::String(text) => {
            text.ends_with('\n') && {
                text.pop();
                true
            }
        }
        _ => false,
    }
}

fn convert(node: Yaml) -> Value {
    match node {
        Yaml::Null => Value::Null,
        Yaml::Boolean(value) => Value::Bool(value),
        Yaml::Integer(value) => Value::from(value),
        Yaml::Real(text) => text
            .parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
            .map_or_else(|| Value::String(text.clone()), Value::Number),
        Yaml::String(text) => Value::String(text),
        Yaml::Array(items) => Value::Array(items.into_iter().map(convert).collect()),
        Yaml::Hash(hash) => {
            let mut map = Map::new();
            for (key, value) in hash {
                map.insert(hash_key(key), convert(value));
            }
            Value::Object(map)
        }
        // Anchors are kept as text: PyYAML *would* expand an alias, so a document that uses one
        // is repaired but not identical. No prompt asks the model for anchors.
        Yaml::Alias(index) => Value::String(format!("*{index}")),
        Yaml::BadValue => Value::Null,
    }
}

fn hash_key(node: Yaml) -> String {
    match node {
        Yaml::String(text) => text,
        Yaml::Integer(value) => value.to_string(),
        Yaml::Boolean(value) => value.to_string(),
        Yaml::Real(text) => text,
        Yaml::Null => "null".to_string(),
        other => format!("{other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sanitize_keeps_tab_and_c1_range() {
        assert_eq!(sanitize_yaml_control_chars("a\tb\u{85}c\u{0}", false), "a\tb\u{85}c");
    }

    #[test]
    fn opening_fence_requires_a_line_break() {
        assert_eq!(opening_fence("```yaml\nkey: 1"), Some(("```", "\nkey: 1")));
        assert_eq!(opening_fence("```yaml key: 1"), None);
        assert_eq!(opening_fence("yml_config: 1"), None);
    }

    #[test]
    fn bare_label_is_only_stripped_as_a_whole_line() {
        assert_eq!(strip_bare_yaml_label("yaml\nkey: 1"), "key: 1");
        assert_eq!(strip_bare_yaml_label("yaml_config: 1"), "yaml_config: 1");
    }

    #[test]
    fn sign_off_after_fence_is_dropped() {
        let text = "a: 1\n```\n\nHope this helps!";
        assert_eq!(drop_sign_off_after_wrapper_fence(text, "```"), "a: 1");
    }

    #[test]
    fn sign_off_is_kept_when_the_tail_is_more_answer() {
        let text = "a: 1\n```\nb: 2";
        assert_eq!(drop_sign_off_after_wrapper_fence(text, "```"), text);
    }

    #[test]
    fn unexpected_keyword_argument_matches_python() {
        let error = TryFixYamlOptions::from_keywords(&[("preserve_null", json!(true))]);
        assert_eq!(
            error,
            Err(YamlError::UnexpectedKeywordArgument {
                function: "try_fix_yaml",
                argument: "preserve_null".to_string(),
            })
        );
        assert_eq!(
            error.expect_err("the keyword is rejected").to_string(),
            "try_fix_yaml() got an unexpected keyword argument 'preserve_null'"
        );
    }

    #[test]
    fn a_block_scalar_at_the_end_of_a_source_without_a_newline_loses_its_break() {
        assert_eq!(load_yaml("key: |\n    a\n    b"), json!({ "key": "a\nb" }));
        // A line after the scalar closes it, so the break is kept.
        assert_eq!(
            load_yaml("key: |\n    a\nother: 1"),
            json!({ "key": "a\n", "other": 1 })
        );
    }

    #[test]
    fn a_wrapper_fence_keeps_the_break_before_it() {
        assert_eq!(load_yaml("```yaml\nkey: |\n    a\n```"), json!({ "key": "a\n" }));
    }

    #[test]
    fn a_labelled_block_inside_prose_is_recovered() {
        let text = "Here is the YAML:\n\n```yaml\nreview:\n  rating: 5\n```\n\nAnd that is all.";
        assert_eq!(load_yaml(text), json!({ "review": { "rating": 5 } }));
    }

    #[test]
    fn non_printable_characters_fail_the_initial_parse() {
        // PyYAML's reader rejects these, so the repair pipeline runs instead of the value parsing.
        assert!(parse_yaml_document("key: value\u{0}").is_err());
        assert_eq!(
            load_yaml("key: value\u{0}\nother: 2"),
            json!({ "key": "value", "other": 2 })
        );
    }
}
