//! Token budgeting, ported from `pr_agent/algo/token_budget.py`.
//!
//! Scope: the parts `review` and `describe` actually call — the input ceiling
//! ([`get_max_input_tokens`]), the per-attempt budget that converts a context window into
//! available input tokens, the request-token count with its framing allowances, and the
//! "prompt does not fit" decision with the error classes that make a model attempt eligible for
//! a fallback model.
//!
//! Not ported, because it is LiteLLM metadata resolution and belongs with the model handler in
//! `pragent-llm`:
//!
//! * `_resolve_max_tokens`/`get_max_tokens`: the LiteLLM `get_model_info` lookup and the
//!   provider-qualified alias ordering;
//! * `prepare_model_token_limits` and the OpenRouter context fetch;
//! * `get_output_token_limit`, `resolve_output_reserve`'s per-provider table, and
//!   `normalize_request_prompts`/`build_request_messages`, which are handler callbacks.
//!
//! `AttemptTokenBudget::output_token_reserve` exists so a handler can still supply those.

use std::fmt;

use serde_json::Value;

use crate::render::PromptRenderer;
use crate::tokens::TokenCounter;

/// Per-message framing tokens, matching Python's `MESSAGE_FRAMING_TOKEN_ALLOWANCE`.
pub const MESSAGE_FRAMING_TOKEN_ALLOWANCE: u64 = 16;
/// Reply framing tokens, matching Python's `REPLY_FRAMING_TOKEN_ALLOWANCE`.
pub const REPLY_FRAMING_TOKEN_ALLOWANCE: u64 = 16;
/// What `fit_optional_text` appends where it cut the text.
pub const DEFAULT_TRUNCATION_MARKER: &str = "\n...(truncated)\n";

/// The maintained native input ceiling for the GPT-6 family, from `algo/__init__.py`.
const GPT6_MAX_INPUT_TOKENS: [(&str, u64); 4] = [
    ("gpt-6-sol", 922_000),
    ("gpt-6-luna", 922_000),
    ("gpt-6.1-sol", 922_000),
    ("gpt-6.1-terra", 922_000),
];

/// The GPT-6 aliases, from `algo/__init__.py`.
const GPT6_MODELS: [&str; 5] = ["gpt-6-astra", "gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol", "gpt-6.1-terra"];
/// OpenRouter routing suffixes, from `algo/__init__.py`.
const GPT6_OPENROUTER_ROUTING_SUFFIXES: [&str; 4] = [":nitro", ":floor", ":online", ":exacto"];
/// Sol-tier and Terra models that share the OpenAI-compatible provider bridge.
const GPT6_PROVIDER_BRIDGE_MODELS: [&str; 4] = ["gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol", "gpt-6.1-terra"];

/// Why a model attempt cannot carry this prompt.
///
/// Python splits these into `FallbackEligibleError` (another model may have a bigger window) and
/// a plain `ValueError` (a configuration mistake that no retry can fix); the flag is what the
/// caller branches on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetError {
    kind: BudgetErrorKind,
    message: String,
}

/// The failure class, mirroring the Python exception hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetErrorKind {
    /// Another model may resolve it: Python's `FallbackEligibleError`.
    FallbackEligible,
    /// The model's context window could not be looked up, not a fit failure: Python's
    /// `ModelContextPreparationError`, which is also fallback eligible.
    ModelContextUnavailable,
    /// A configuration value the request needs is missing or unusable.
    Configuration,
}

impl BudgetError {
    /// A prompt that does not fit this model, but may fit another.
    #[must_use]
    pub fn fallback_eligible(message: impl Into<String>) -> Self {
        Self {
            kind: BudgetErrorKind::FallbackEligible,
            message: message.into(),
        }
    }

    /// A context window that could not be prepared.
    #[must_use]
    pub fn context_unavailable(message: impl Into<String>) -> Self {
        Self {
            kind: BudgetErrorKind::ModelContextUnavailable,
            message: message.into(),
        }
    }

    /// A configuration mistake.
    #[must_use]
    pub fn configuration(message: impl Into<String>) -> Self {
        Self {
            kind: BudgetErrorKind::Configuration,
            message: message.into(),
        }
    }

    /// The class a caller branches on.
    #[must_use]
    pub fn kind(&self) -> BudgetErrorKind {
        self.kind
    }

    /// Whether another model attempt may succeed, which is Python's
    /// `except FallbackEligibleError` branch.
    #[must_use]
    pub fn is_fallback_eligible(&self) -> bool {
        matches!(
            self.kind,
            BudgetErrorKind::FallbackEligible | BudgetErrorKind::ModelContextUnavailable
        )
    }
}

impl fmt::Display for BudgetError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for BudgetError {}

impl From<BudgetError> for pragent_core::PragentError {
    fn from(error: BudgetError) -> Self {
        pragent_core::PragentError::Token(error.message)
    }
}

/// One offset of a model's window, matching Python's `get_max_input_tokens`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InputCeilingOptions {
    /// LiteLLM's `custom_llm_provider`, when the host configured one.
    pub custom_llm_provider: Option<String>,
    /// An explicit native-route decision, overriding route inference.
    pub native_route_override: Option<bool>,
}

/// The maintained native input ceiling for `model`, or `None` when the model has none.
///
/// Python applies the same alias normalisation as the request router before looking the model up
/// in `GPT6_MAX_INPUT_TOKENS`, and reports no ceiling for a non-native route, where a gateway
/// decides the limit.
#[must_use]
pub fn get_max_input_tokens(model: &str, options: &InputCeilingOptions) -> Option<u64> {
    let (model_base, native_route) = gpt6_budget_model(model, options);
    if !native_route {
        return None;
    }
    GPT6_MAX_INPUT_TOKENS
        .iter()
        .find(|(name, _)| *name == model_base)
        .map(|(_, tokens)| *tokens)
}

/// Resolve a GPT-6 budget alias and identify its native provider route.
///
/// The settings-dependent part of Python's `_gpt6_budget_model` (API base, router key) only
/// decides `native_route_override` for `gpt-6.1-terra`; it travels in
/// [`InputCeilingOptions::native_route_override`] instead of being re-derived from configuration.
fn gpt6_budget_model<'a>(model: &'a str, options: &InputCeilingOptions) -> (&'a str, bool) {
    let configured = options
        .custom_llm_provider
        .as_deref()
        .unwrap_or_default()
        .trim()
        .to_lowercase();
    let openrouter_route = configured == "openrouter" || (configured.is_empty() && model.starts_with("openrouter/"));
    let mut model_base = model.strip_prefix("openrouter/").unwrap_or(model);

    let mut provider_model_base: Option<&str> = None;
    if let Some(rest) = model_base
        .strip_prefix("azure_ai/")
        .or_else(|| model_base.strip_prefix("aiohttp_openai/"))
    {
        provider_model_base = Some(rest.strip_suffix("_thinking").unwrap_or(rest));
    }
    if let Some(bridged) = provider_model_base
        && GPT6_PROVIDER_BRIDGE_MODELS.contains(&bridged)
    {
        model_base = bridged;
    }
    loop {
        let trimmed = model_base
            .strip_prefix("openai/")
            .or_else(|| model_base.strip_prefix("azure/"));
        match trimmed {
            Some(trimmed) if trimmed != model_base => model_base = trimmed,
            _ => break,
        }
    }
    if openrouter_route
        && let Some((head, _)) = model_base.rsplit_once(':')
        && GPT6_OPENROUTER_ROUTING_SUFFIXES
            .iter()
            .any(|suffix| model_base.ends_with(suffix))
    {
        model_base = head;
    }
    let model_base = model_base.strip_suffix("_thinking").unwrap_or(model_base);
    let native_route = openrouter_route
        || (matches!(
            configured.as_str(),
            "" | "openai" | "aiohttp_openai" | "azure" | "azure_ai"
        ) && !model.starts_with("openrouter/"));
    let native_route = options.native_route_override.unwrap_or(native_route);
    (model_base, native_route)
}

/// Whether `model` is one the GPT-6 family budget rules apply to.
#[must_use]
pub fn is_gpt6_model(model: &str) -> bool {
    GPT6_MODELS.contains(&model)
}

/// A handler callback that resolves per-model output headroom.
pub type OutputTokenReserve = dyn Fn(&str, u64) -> Option<u64> + Send + Sync;

/// One attempted model's token accounting, mirroring `AttemptTokenBudget`.
#[derive(Clone)]
pub struct AttemptTokenBudget {
    model: String,
    counter: TokenCounter,
    context_window: u64,
    max_input_tokens: Option<u64>,
    prompt_tokens: u64,
    output_token_reserve: Option<std::sync::Arc<OutputTokenReserve>>,
}

impl std::fmt::Debug for AttemptTokenBudget {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AttemptTokenBudget")
            .field("model", &self.model)
            .field("context_window", &self.context_window)
            .field("max_input_tokens", &self.max_input_tokens)
            .field("prompt_tokens", &self.prompt_tokens)
            .field("has_output_token_reserve", &self.output_token_reserve.is_some())
            .finish()
    }
}

impl AttemptTokenBudget {
    /// A budget whose window and tokenizer belong to `model`.
    #[must_use]
    pub fn new(model: impl Into<String>, context_window: u64, max_input_tokens: Option<u64>) -> Self {
        let model = model.into();
        Self {
            counter: TokenCounter::new(model.clone()),
            model,
            context_window,
            max_input_tokens,
            prompt_tokens: 0,
            output_token_reserve: None,
        }
    }

    /// A budget with the model's conservative window resolved from its input ceiling.
    ///
    /// The caller passes the window it resolved (a handler's `get_model_token_limits`); this
    /// constructor only derives the GPT-6 input ceiling.
    #[must_use]
    pub fn for_model(model: &str, context_window: u64, ceiling: &InputCeilingOptions) -> Self {
        Self::new(model, context_window, get_max_input_tokens(model, ceiling))
    }

    /// Attach the handler callback that resolves per-model output headroom.
    #[must_use]
    pub fn with_output_token_reserve<F>(mut self, reserve: F) -> Self
    where
        F: Fn(&str, u64) -> Option<u64> + Send + Sync + 'static,
    {
        self.output_token_reserve = Some(std::sync::Arc::new(reserve));
        self
    }

    /// The model this budget counts for.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The tokenizer bound to this attempt.
    #[must_use]
    pub fn counter(&self) -> &TokenCounter {
        &self.counter
    }

    /// The tokens of the fixed prompt pair, as set after rendering.
    #[must_use]
    pub fn prompt_tokens(&self) -> u64 {
        self.prompt_tokens
    }

    /// Record the fixed prompt size this budget was prepared for.
    pub fn set_prompt_tokens(&mut self, tokens: u64) {
        self.prompt_tokens = tokens;
    }

    /// Resolve output headroom without flattening a consumer-specific minimum.
    #[must_use]
    pub fn resolve_output_reserve(&self, default_output_tokens: u64, preserve_minimum: bool) -> u64 {
        let resolved = self
            .output_token_reserve
            .as_ref()
            .and_then(|reserve| reserve(&self.model, default_output_tokens))
            .unwrap_or(default_output_tokens);
        if preserve_minimum {
            resolved.max(default_output_tokens)
        } else {
            resolved
        }
    }

    /// The complete request-input limit for this attempt.
    #[must_use]
    pub fn input_token_limit(
        &self,
        default_output_tokens: u64,
        preserve_minimum: bool,
        additional_input_reserve: u64,
    ) -> u64 {
        let output_reserve = self.resolve_output_reserve(default_output_tokens, preserve_minimum);
        let mut capacity = self.context_window.saturating_sub(output_reserve);
        if let Some(ceiling) = self.max_input_tokens {
            capacity = capacity.min(ceiling);
        }
        capacity.saturating_sub(additional_input_reserve)
    }

    /// Remaining input capacity, clamped at zero unless `clamp` is off.
    ///
    /// `clamp: false` preserves the strict hard stops packers rely on.
    #[must_use]
    pub fn available_tokens(
        &self,
        default_output_tokens: u64,
        preserve_minimum: bool,
        prompt_tokens: Option<u64>,
        clamp: bool,
    ) -> i64 {
        let fixed = prompt_tokens.unwrap_or(self.prompt_tokens);
        let capacity =
            i64::try_from(self.input_token_limit(default_output_tokens, preserve_minimum, 0)).unwrap_or(i64::MAX);
        let available = capacity.saturating_sub(i64::try_from(fixed).unwrap_or(i64::MAX));
        if clamp { available.max(0) } else { available }
    }

    /// Remaining input capacity, or the fallback-eligible failure Python raises.
    pub fn require_input_capacity(
        &self,
        default_output_tokens: u64,
        preserve_minimum: bool,
    ) -> Result<u64, BudgetError> {
        let available = self.available_tokens(default_output_tokens, preserve_minimum, None, false);
        if available <= 0 {
            return Err(BudgetError::fallback_eligible(format!(
                "The required prompt leaves no input capacity for {}",
                self.model
            )));
        }
        u64::try_from(available).map_err(|_| {
            BudgetError::fallback_eligible(format!(
                "The required prompt leaves no input capacity for {}",
                self.model
            ))
        })
    }

    /// Count the exact request: message contents plus framing allowances.
    ///
    /// `image_count` images add `config.image_input_token_allowance` each, and a missing or
    /// unusable allowance is the configuration error Python raises, not a fit failure.
    pub fn count_request_tokens(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        image_count: u64,
        image_input_token_allowance: Option<u64>,
    ) -> Result<u64, BudgetError> {
        let content = self.counter.count(system_prompt) + self.counter.count(user_prompt);
        let mut request = u64::try_from(content).unwrap_or(u64::MAX)
            + MESSAGE_FRAMING_TOKEN_ALLOWANCE * 2
            + REPLY_FRAMING_TOKEN_ALLOWANCE;
        if image_count > 0 {
            let allowance = image_input_token_allowance.ok_or_else(|| {
                BudgetError::configuration("config.image_input_token_allowance must be a non-negative integer")
            })?;
            request += image_count * allowance;
        }
        Ok(request)
    }

    /// Whether the rendered pair fits this attempt's input limit.
    pub fn fits(
        &self,
        rendered: &crate::render::RenderedPrompt,
        default_output_tokens: u64,
        preserve_minimum: bool,
    ) -> Result<bool, BudgetError> {
        let tokens = self.count_request_tokens(&rendered.system, &rendered.user, 0, None)?;
        Ok(tokens <= self.input_token_limit(default_output_tokens, preserve_minimum, 0))
    }

    /// Fit one optional prompt field, shrinking it only as far as the limit requires.
    ///
    /// `render` maps a candidate value of the optional field to the rendered pair, which keeps
    /// this loop independent of how a command injects the field.
    pub fn fit_optional_text<F>(
        &self,
        optional_text: &str,
        render: F,
        options: &FitOptions,
    ) -> Result<FittedPrompt, BudgetError>
    where
        F: Fn(&str) -> Result<crate::render::RenderedPrompt, BudgetError>,
    {
        let input_limit = self.input_token_limit(
            options.default_output_tokens,
            options.preserve_minimum,
            options.additional_input_reserve,
        );

        let prepare = |candidate: &str| -> Result<FittedPrompt, BudgetError> {
            let rendered = render(candidate)?;
            let input_tokens = self.count_request_tokens(
                &rendered.system,
                &rendered.user,
                options.image_count,
                options.image_input_token_allowance,
            )?;
            Ok(FittedPrompt {
                optional_text: candidate.to_string(),
                system_prompt: rendered.system,
                user_prompt: rendered.user,
                input_tokens,
            })
        };

        let full_prompt = prepare(optional_text)?;
        if full_prompt.input_tokens <= input_limit {
            return Ok(full_prompt);
        }
        if options.require_full_text {
            return Err(BudgetError::fallback_eligible(format!(
                "The required prompt exceeds the token limit for {}",
                self.model
            )));
        }

        let empty_prompt = prepare("")?;
        if empty_prompt.input_tokens > input_limit {
            return Err(BudgetError::fallback_eligible(format!(
                "The required prompt exceeds the token limit for {}",
                self.model
            )));
        }
        if optional_text.is_empty() {
            return Ok(empty_prompt);
        }

        let marker = options.truncation_marker.as_str();
        let marker_prompt = prepare(marker)?;
        if marker_prompt.input_tokens > input_limit {
            return Err(BudgetError::fallback_eligible(format!(
                "The truncation marker does not fit the token limit for {}",
                self.model
            )));
        }
        let mut best_prompt = marker_prompt.clone();

        // Work in token ids so a cut cannot split a multi-byte character.
        let encoder = self.counter.encoder();
        let encoded = encoder.encode_ordinary(optional_text);
        let keep_tail = options.keep == TextRetention::Suffix;
        let retain = |count: usize| -> String {
            let retained: Vec<u32> = if keep_tail {
                encoded[encoded.len().saturating_sub(count)..].to_vec()
            } else {
                encoded[..count.min(encoded.len())].to_vec()
            };
            crate::tokens::decode_lossy(encoder, &retained, keep_tail)
        };

        let marker_capacity = input_limit.saturating_sub(marker_prompt.input_tokens);
        let mut keep_tokens = u64::try_from(encoded.len().saturating_sub(1))
            .unwrap_or(u64::MAX)
            .min(marker_capacity);
        while keep_tokens > 0 {
            let retained_text = retain(usize::try_from(keep_tokens).unwrap_or(usize::MAX));
            let candidate = match options.keep {
                TextRetention::Suffix => format!("{marker}{}", retained_text.trim_start()),
                TextRetention::Prefix => format!("{}{marker}", retained_text.trim_end()),
            };
            let candidate_prompt = prepare(&candidate)?;
            if candidate_prompt.input_tokens <= input_limit {
                best_prompt = candidate_prompt;
                break;
            }
            let candidate_cost = candidate_prompt
                .input_tokens
                .saturating_sub(marker_prompt.input_tokens)
                .max(1);
            let scaled_keep = keep_tokens.saturating_mul(marker_capacity) / candidate_cost;
            keep_tokens = (keep_tokens - 1).min(scaled_keep);
        }

        if best_prompt.input_tokens > input_limit {
            return Err(BudgetError::fallback_eligible(format!(
                "Failed to fit the optional prompt text for {}",
                self.model
            )));
        }
        Ok(best_prompt)
    }
}

/// Which end of the optional text a truncation keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextRetention {
    /// Keep the start of the text.
    #[default]
    Prefix,
    /// Keep the end of the text.
    Suffix,
}

/// Options for [`AttemptTokenBudget::fit_optional_text`].
#[derive(Debug, Clone)]
pub struct FitOptions {
    /// Output headroom the request reserves.
    pub default_output_tokens: u64,
    /// Never reserve less than `default_output_tokens`.
    pub preserve_minimum: bool,
    /// Extra input a caller reserves for the reply's context.
    pub additional_input_reserve: u64,
    /// Images attached to the request.
    pub image_count: u64,
    /// Per-image token allowance from configuration.
    pub image_input_token_allowance: Option<u64>,
    /// Which end of the optional text to keep.
    pub keep: TextRetention,
    /// Text that marks where the field was cut.
    pub truncation_marker: String,
    /// Fail instead of truncating, when the caller cannot lose any of the text.
    pub require_full_text: bool,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            default_output_tokens: 0,
            preserve_minimum: false,
            additional_input_reserve: 0,
            image_count: 0,
            image_input_token_allowance: None,
            keep: TextRetention::Prefix,
            truncation_marker: DEFAULT_TRUNCATION_MARKER.to_string(),
            require_full_text: false,
        }
    }
}

/// A prompt pair that fits one model attempt, mirroring `FittedPrompt`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FittedPrompt {
    /// The optional text as it will be dispatched.
    pub optional_text: String,
    /// The rendered system prompt.
    pub system_prompt: String,
    /// The rendered user prompt.
    pub user_prompt: String,
    /// Tokens of the whole request, framing included.
    pub input_tokens: u64,
}

/// Clip `text` to roughly `max_tokens`, keeping Python's character-to-token heuristic.
///
/// Python applies a 0.9 safety factor because the character-to-token ratio varies; the result is
/// a prefix whose token count is at most the limit for text the ratio estimate holds for, so a
/// caller that needs a hard guarantee counts the result again.
#[must_use]
pub fn clip_tokens(
    text: &str,
    max_tokens: u64,
    counter: &TokenCounter,
    add_three_dots: bool,
    num_input_tokens: Option<u64>,
    delete_last_line: bool,
) -> String {
    if text.is_empty() {
        return text.to_string();
    }
    if max_tokens == 0 {
        return String::new();
    }
    let input_tokens = num_input_tokens.unwrap_or_else(|| u64::try_from(counter.count(text)).unwrap_or(u64::MAX));
    if input_tokens <= max_tokens {
        return text.to_string();
    }
    #[allow(clippy::cast_precision_loss)]
    let chars_per_token = text.chars().count() as f64 / input_tokens as f64;
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation
    )]
    let num_output_chars = (0.9 * chars_per_token * max_tokens as f64) as usize;
    if num_output_chars == 0 {
        return String::new();
    }
    let clipped: String = text.chars().take(num_output_chars).collect();
    let mut clipped = if delete_last_line {
        match clipped.rsplit_once('\n') {
            Some((head, _)) => head.to_string(),
            None => clipped,
        }
    } else {
        clipped
    };
    if add_three_dots {
        clipped.push_str("\n...(truncated)");
    }
    clipped
}

/// The settings a request needs before a budget can be built, mirroring the scattered
/// `get_settings()` reads Python performs.
#[derive(Debug, Clone, Default)]
pub struct BudgetSettings {
    /// `config.custom_model_max_tokens`, when it is a positive integer.
    pub custom_model_max_tokens: Option<u64>,
    /// `config.max_model_tokens`, when it is a positive integer.
    pub max_model_tokens: Option<u64>,
    /// `config.image_input_token_allowance`.
    pub image_input_token_allowance: Option<u64>,
}

impl BudgetSettings {
    /// Read the budget keys from a settings snapshot.
    ///
    /// A quoted number, an environment-parsed integer and a missing key all arrive here; only a
    /// positive integer is used, which is the coercion Python's `_as_int` performs.
    #[must_use]
    pub fn from_view(view: &dyn pragent_core::ports::SettingsView) -> Self {
        Self {
            custom_model_max_tokens: positive_int(view, "config.custom_model_max_tokens"),
            max_model_tokens: positive_int(view, "config.max_model_tokens"),
            image_input_token_allowance: non_negative_int(view, "config.image_input_token_allowance"),
        }
    }

    /// Apply `config.max_model_tokens` as the cap on a resolved model limit.
    #[must_use]
    pub fn cap_model_limit(&self, limit: u64) -> u64 {
        match self.max_model_tokens {
            Some(cap) if cap > 0 => cap.min(limit),
            _ => limit,
        }
    }
}

fn positive_int(view: &dyn pragent_core::ports::SettingsView, key: &str) -> Option<u64> {
    as_int(view.raw(key)?).filter(|value| *value > 0)
}

fn non_negative_int(view: &dyn pragent_core::ports::SettingsView, key: &str) -> Option<u64> {
    as_int(view.raw(key)?)
}

fn as_int(value: &Value) -> Option<u64> {
    match value {
        Value::Number(number) => number.as_u64(),
        Value::String(text) => text.trim().parse().ok(),
        Value::Bool(_) | Value::Null | Value::Array(_) | Value::Object(_) => None,
    }
}

/// Render a candidate optional field and report whether the result fits, without a full
/// [`AttemptTokenBudget`].
///
/// Used by callers that only need the decision, for example a chunking loop that wants to try the
/// next smaller chunk.
pub fn prompt_fits(
    renderer: &PromptRenderer,
    counter: &TokenCounter,
    system: &str,
    user: &str,
    variables: &Value,
    input_limit: u64,
) -> Result<bool, BudgetError> {
    let rendered = renderer
        .render_pair(system, user, variables)
        .map_err(|error| BudgetError::configuration(error.to_string()))?;
    let content = counter.count(&rendered.system) + counter.count(&rendered.user);
    Ok(u64::try_from(content).unwrap_or(u64::MAX) <= input_limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_gpt6_route_has_an_input_ceiling() {
        let ceiling = get_max_input_tokens("gpt-6.1-sol", &InputCeilingOptions::default());
        assert_eq!(ceiling, Some(922_000));
    }

    #[test]
    fn a_gateway_route_has_no_input_ceiling() {
        // OpenRouter serves the model itself, so it keeps the ceiling; a custom proxy does not.
        let openrouter = InputCeilingOptions {
            custom_llm_provider: Some("openrouter".to_string()),
            native_route_override: None,
        };
        assert_eq!(get_max_input_tokens("gpt-6.1-sol", &openrouter), Some(922_000));
        let proxy = InputCeilingOptions {
            custom_llm_provider: Some("vertex_ai".to_string()),
            native_route_override: None,
        };
        assert_eq!(get_max_input_tokens("gpt-6.1-sol", &proxy), None);
    }

    #[test]
    fn provider_prefix_and_thinking_suffix_are_normalised() {
        let options = InputCeilingOptions::default();
        assert_eq!(get_max_input_tokens("openai/gpt-6-sol", &options), Some(922_000));
        assert_eq!(get_max_input_tokens("gpt-6-sol_thinking", &options), Some(922_000));
    }

    #[test]
    fn budget_reports_remaining_capacity() {
        let budget = AttemptTokenBudget::new("gpt-4o-mini", 128_000, None);
        assert_eq!(budget.input_token_limit(8_000, false, 0), 120_000);
        assert_eq!(budget.available_tokens(8_000, false, Some(120_000), false), 0);
        assert_eq!(budget.available_tokens(8_000, false, Some(130_000), false), -10_000);
        assert_eq!(budget.available_tokens(8_000, false, Some(130_000), true), 0);
    }

    #[test]
    fn no_input_capacity_is_fallback_eligible() {
        let budget = AttemptTokenBudget::new("gpt-4o-mini", 1_000, None);
        let error = budget.require_input_capacity(1_000, false).expect_err("no capacity");
        assert!(error.is_fallback_eligible());
        assert_eq!(
            error.to_string(),
            "The required prompt leaves no input capacity for gpt-4o-mini"
        );
    }

    #[test]
    fn max_input_tokens_caps_the_whole_request() {
        // The ceiling bounds the complete request input, so it is compared with the capacity
        // left after the output reserve, not subtracted from it again.
        let budget = AttemptTokenBudget::new("gpt-4o-mini", 1_000_000, Some(200_000));
        assert_eq!(budget.input_token_limit(8_000, false, 0), 200_000);
        let small_window = AttemptTokenBudget::new("gpt-4o-mini", 100_000, Some(200_000));
        assert_eq!(small_window.input_token_limit(8_000, false, 0), 92_000);
    }

    #[test]
    fn request_tokens_include_framing() {
        let budget = AttemptTokenBudget::new("gpt-4o-mini", 128_000, None);
        let tokens = budget.count_request_tokens("", "", 0, None).expect("counts");
        assert_eq!(
            tokens,
            MESSAGE_FRAMING_TOKEN_ALLOWANCE * 2 + REPLY_FRAMING_TOKEN_ALLOWANCE
        );
    }

    #[test]
    fn images_need_a_configured_allowance() {
        let budget = AttemptTokenBudget::new("gpt-4o-mini", 128_000, None);
        let error = budget.count_request_tokens("", "", 1, None).expect_err("allowance");
        assert!(!error.is_fallback_eligible());
        assert_eq!(error.kind(), BudgetErrorKind::Configuration);
    }
}
