//! Jinja2-compatible prompt rendering, ported from `TokenHandler._get_system_user_tokens` and
//! `AttemptTokenBudget.render_prompt_templates`.
//!
//! The Python environment is `SandboxedEnvironment(undefined=StrictUndefined)`, which means:
//!
//! * `trim_blocks` and `lstrip_blocks` are **off**, so the newline after a block tag and the
//!   indentation before it stay in the output;
//! * `keep_trailing_newline` is **off**, so one trailing newline of the template source is
//!   dropped before rendering;
//! * autoescaping is off, so code and diffs reach the model unmangled;
//! * a referenced-but-missing variable is an error that names the variable, never an empty
//!   string.
//!
//! [`PromptRenderer`] configures `minijinja` to match and adds the two Python behaviours a
//! template can observe: `str()` formatting (`None`, `True`, dict and list reprs) and the
//! mapping methods (`x.get('key', default)`) Jinja2 exposes.

use std::fmt::Write as _;
use std::sync::Arc;

use minijinja::value::{Value as JinjaValue, ValueKind, from_args};
use minijinja::{AutoEscape, Environment, Error, ErrorKind, Output, State, escape_formatter};
use pragent_core::{PragentError, Result};
use serde_json::Value;

/// One rendered system/user prompt pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedPrompt {
    /// The rendered system prompt.
    pub system: String,
    /// The rendered user prompt.
    pub user: String,
}

impl RenderedPrompt {
    /// Python's `_get_system_user_tokens` sum: system plus user, counted separately.
    #[must_use]
    pub fn token_count(&self, counter: &crate::tokens::TokenCounter) -> usize {
        counter.count(&self.system) + counter.count(&self.user)
    }
}

/// A Jinja2-compatible renderer.
///
/// Cheap to clone: the environment is behind an `Arc`, which also makes it safe to share across
/// concurrent requests.
#[derive(Debug, Clone)]
pub struct PromptRenderer {
    environment: Arc<Environment<'static>>,
}

impl Default for PromptRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl PromptRenderer {
    /// Build the Jinja2-compatible environment.
    #[must_use]
    pub fn new() -> Self {
        let mut environment = Environment::new();
        environment.set_undefined_behavior(minijinja::UndefinedBehavior::Strict);
        // Jinja2's Environment defaults, restated so a minijinja default change cannot move them.
        environment.set_trim_blocks(false);
        environment.set_lstrip_blocks(false);
        environment.set_keep_trailing_newline(false);
        environment.set_formatter(python_formatter);
        environment.set_unknown_method_callback(python_method);
        Self {
            environment: Arc::new(environment),
        }
    }

    /// Render `template` with `variables`.
    ///
    /// A variable the template references and `variables` lacks is an error naming it, matching
    /// `StrictUndefined`; Python's wording is `'name' is undefined`, minijinja's
    /// `undefined value (name is undefined)`, so the name is preserved and the sentence is not.
    pub fn render(&self, template: &str, variables: &Value) -> Result<String> {
        let variables = JinjaValue::from_serialize(variables);
        self.environment
            .render_str(template, variables)
            .map_err(|error| PragentError::Prompt(describe_render_error(template, &error)))
    }

    /// Render the system and user templates of one prompt.
    pub fn render_pair(&self, system: &str, user: &str, variables: &Value) -> Result<RenderedPrompt> {
        Ok(RenderedPrompt {
            system: self.render(system, variables)?,
            user: self.render(user, variables)?,
        })
    }

    /// Render the pair and append the host-only system instructions the way
    /// `append_protected_system_instructions` does.
    pub fn render_pair_with_instructions(
        &self,
        system: &str,
        user: &str,
        variables: &Value,
        protected_instructions: &str,
    ) -> Result<RenderedPrompt> {
        let mut rendered = self.render_pair(system, user, variables)?;
        rendered.system = append_protected_system_instructions(&rendered.system, protected_instructions);
        Ok(rendered)
    }
}

/// Append host-only instructions after a command's own system prompt.
///
/// Mirrors `pr_agent/algo/instruction_context.py`: empty instructions change nothing, and an
/// empty command prompt is replaced rather than prefixed with blank lines.
#[must_use]
pub fn append_protected_system_instructions(system_prompt: &str, protected_instructions: &str) -> String {
    let protected = protected_instructions.trim();
    if protected.is_empty() {
        return system_prompt.to_string();
    }
    if system_prompt.trim().is_empty() {
        return protected.to_string();
    }
    format!("{}\n\n{protected}", system_prompt.trim_end())
}

/// Turn a minijinja failure into the message a caller logs, keeping the undefined-variable name.
///
/// `StrictUndefined` fails at output time, after minijinja has forgotten which expression produced
/// the value, so the name is recovered from the template line the error points at. Jinja2 reports
/// `'name' is undefined`; a line it cannot attribute keeps the line itself, which still names
/// every variable on it.
fn describe_render_error(template: &str, error: &Error) -> String {
    if error.kind() != ErrorKind::UndefinedError {
        return error.to_string();
    }
    let Some(line_number) = error.line() else {
        return "undefined value: a variable the template references is missing from the variables".to_string();
    };
    let line = template.split('\n').nth(line_number.saturating_sub(1)).unwrap_or("");
    match expression_identifier(line) {
        Some(name) => format!("'{name}' is undefined"),
        None => format!("undefined value in template line {line_number}: {}", line.trim()),
    }
}

/// The variable name a template line prints, when it prints exactly one plain name or path.
fn expression_identifier(line: &str) -> Option<&str> {
    let start = line.find("{{")? + 2;
    let end = line[start..].find("}}")? + start;
    let expression = line[start..end].trim();
    if expression.is_empty() {
        return None;
    }
    let valid = expression.split('.').all(|segment| {
        let mut characters = segment.chars();
        matches!(characters.next(), Some(first) if first.is_ascii_alphabetic() || first == '_')
            && characters.all(|character| character.is_ascii_alphanumeric() || character == '_')
    });
    valid.then_some(expression)
}

/// Jinja2 renders values with Python's `str()`, which differs from minijinja for `None`,
/// booleans and containers.
fn python_formatter(out: &mut Output<'_>, state: &State<'_, '_>, value: &JinjaValue) -> std::result::Result<(), Error> {
    if !matches!(state.auto_escape(), AutoEscape::None) {
        return escape_formatter(out, state, value);
    }
    out.write_str(&python_str(value)).map_err(Error::from)
}

fn python_str(value: &JinjaValue) -> String {
    if value.is_none() {
        return "None".to_string();
    }
    if value.is_undefined() {
        return "Undefined".to_string();
    }
    match value.kind() {
        ValueKind::Bool => if value.is_true() { "True" } else { "False" }.to_string(),
        ValueKind::Seq => {
            let items: Vec<String> = value
                .try_iter()
                .map(|iterator| iterator.map(|item| python_repr(&item)).collect())
                .unwrap_or_default();
            format!("[{}]", items.join(", "))
        }
        ValueKind::Map => {
            let mut rendered = String::from("{");
            let mut first = true;
            if let Ok(iterator) = value.try_iter() {
                for key in iterator {
                    if !first {
                        rendered.push_str(", ");
                    }
                    first = false;
                    let item = value.get_item(&key).unwrap_or(JinjaValue::UNDEFINED);
                    let _ = write!(rendered, "{}: {}", python_repr(&key), python_repr(&item));
                }
            }
            rendered.push('}');
            rendered
        }
        _ => match value.as_str() {
            Some(text) => text.to_string(),
            None => value.to_string(),
        },
    }
}

fn python_repr(value: &JinjaValue) -> String {
    match value.as_str() {
        Some(text) => {
            let mut rendered = String::with_capacity(text.len() + 2);
            rendered.push('\'');
            for character in text.chars() {
                match character {
                    '\\' => rendered.push_str("\\\\"),
                    '\'' => rendered.push_str("\\'"),
                    '\n' => rendered.push_str("\\n"),
                    '\r' => rendered.push_str("\\r"),
                    '\t' => rendered.push_str("\\t"),
                    other => rendered.push(other),
                }
            }
            rendered.push('\'');
            rendered
        }
        None => python_str(value),
    }
}

/// Jinja2 exposes Python mapping methods; minijinja reports them as unknown.
///
/// Only `get` appears in the packaged prompts (`artifact_context.get('artifacts', [...])`), and
/// the fallback default must win only when the key is *missing*, not when its value is null.
fn python_method(
    state: &State<'_, '_>,
    value: &JinjaValue,
    method: &str,
    args: &[JinjaValue],
) -> std::result::Result<JinjaValue, Error> {
    if value.kind() != ValueKind::Map {
        return Err(Error::from(ErrorKind::UnknownMethod));
    }
    match method {
        "get" => {
            let (key, default): (JinjaValue, Option<JinjaValue>) = from_args(args)?;
            match value.get_item(&key) {
                Ok(found) if !found.is_undefined() => Ok(found),
                _ => Ok(default.unwrap_or(JinjaValue::UNDEFINED)),
            }
        }
        "items" => state.apply_filter("items", std::slice::from_ref(value)),
        "keys" => state.apply_filter("keys", std::slice::from_ref(value)),
        "values" => state.apply_filter("values", std::slice::from_ref(value)),
        _ => Err(Error::from(ErrorKind::UnknownMethod)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn render(template: &str, variables: Value) -> String {
        PromptRenderer::new()
            .render(template, &variables)
            .expect("template renders")
    }

    #[test]
    fn a_missing_variable_is_an_error_that_names_it() {
        let error = PromptRenderer::new()
            .render("review {{ missing_variable }}", &json!({}))
            .expect_err("strict undefined");
        assert!(
            error.to_string().contains("missing_variable"),
            "message names the variable: {error}"
        );
    }

    #[test]
    fn block_tags_keep_their_line_breaks() {
        // trim_blocks is off in the Python environment, so the newline after `{% if %}` stays.
        let template = "a{% if flag %}\nb{% endif %}\nc";
        assert_eq!(render(template, json!({ "flag": true })), "a\nb\nc");
        assert_eq!(render(template, json!({ "flag": false })), "a\nc");
    }

    #[test]
    fn one_trailing_newline_is_dropped() {
        assert_eq!(render("a\n", json!({})), "a");
        assert_eq!(render("a\n\n", json!({})), "a\n");
    }

    #[test]
    fn whitespace_control_markers_are_honoured() {
        let template = "a\n{%- if flag %}\nb\n{%- endif %}\n";
        assert_eq!(render(template, json!({ "flag": true })), "a\nb");
    }

    #[test]
    fn python_str_formatting_is_used() {
        assert_eq!(render("{{ value }}", json!({ "value": null })), "None");
        assert_eq!(render("{{ value }}", json!({ "value": true })), "True");
        assert_eq!(render("{{ value }}", json!({ "value": ["a", 1] })), "['a', 1]");
        assert_eq!(render("{{ value }}", json!({ "value": { "k": "v" } })), "{'k': 'v'}");
    }

    #[test]
    fn mapping_get_method_takes_a_default() {
        let template = "{{ data.get('items', ['fallback']) }}";
        assert_eq!(render(template, json!({ "data": {} })), "['fallback']");
        assert_eq!(render(template, json!({ "data": { "items": ["a"] } })), "['a']");
    }

    #[test]
    fn undefined_is_visible_to_the_defined_test() {
        let template = "{% if ticket is defined and ticket %}yes{% else %}no{% endif %}";
        assert_eq!(render(template, json!({})), "no");
    }

    #[test]
    fn protected_instructions_are_appended_after_a_blank_line() {
        assert_eq!(
            append_protected_system_instructions("system\n", "host rule"),
            "system\n\nhost rule"
        );
        assert_eq!(append_protected_system_instructions("system", ""), "system");
        assert_eq!(append_protected_system_instructions("  ", "host rule"), "host rule");
    }
}
