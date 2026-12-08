//! Retry, fallback, sampling and accounting policy shared by every backend.
//!
//! Python has this policy in three places: the tenacity decorator on
//! `LiteLLMAIHandler._chat_completion_with_retry` (same-model retries), the
//! `retry_with_fallback_models` loop in `algo/pr_processing.py` (the model chain) and the request
//! shaping inside `_chat_completion_with_retry` (temperature, output cap, reasoning effort, `user`
//! and session id). The port keeps all of it here so a backend only translates a prepared
//! [`ChatRequest`] into its wire format.
//!
//! Differences from Python that this layer makes on purpose:
//!
//! - no LiteLLM model metadata, so "does this model accept `temperature`/`reasoning_effort`" comes
//!   from the operator's lists plus family rules, and a provider that rejects `temperature` is
//!   learned at runtime and retried once without it;
//! - the retry delay is configurable on [`PolicyConfig`] so tests do not wait real seconds.

use std::collections::BTreeSet;
use std::str::FromStr;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use pragent_core::llm::{AiError, AiErrorKind, ChatMessage, ChatRequest, Role};
use serde_json::{Value, json};

use crate::error::is_model_not_found;
use crate::model::{is_adaptive_claude_model, is_claude_model, is_reasoning_model};
use crate::params::RequestParams;
use crate::settings::{ClaudeThinking, DEFAULT_ANTHROPIC_MAX_TOKENS, LlmSettings};

/// Sampling temperature the Python handler defaults to.
pub const DEFAULT_TEMPERATURE: f32 = 0.2;

/// Longest `Retry-After` honoured; a longer one waits with jitter instead.
pub const MAX_RETRY_AFTER: Duration = Duration::from_secs(30);

/// First backoff step when the provider sends no `Retry-After`.
pub const DEFAULT_BASE_DELAY: Duration = Duration::from_secs(1);

/// Backoff ceiling, matching tenacity's `wait_random_exponential(max=20)`.
pub const DEFAULT_MAX_DELAY: Duration = Duration::from_secs(20);

/// Same-model attempts for a request the provider rejected outright (Python `MODEL_RETRIES`).
const REJECTED_MODEL_RETRIES: u32 = 2;

/// Reasoning effort levels, matching `pr_agent/algo/utils.py::ReasoningEffort`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ReasoningEffort {
    /// Reasoning disabled.
    None,
    /// Provider-specific minimum.
    Minimal,
    /// Low.
    Low,
    /// Provider default.
    Medium,
    /// High.
    High,
    /// Above high, where the provider supports it.
    Xhigh,
    /// Highest level.
    Max,
}

impl ReasoningEffort {
    /// The wire spelling.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }

    /// Whether the level actually asks for reasoning.
    pub fn is_enabled(&self) -> bool {
        !matches!(self, Self::None)
    }
}

impl FromStr for ReasoningEffort {
    type Err = ();

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "minimal" => Ok(Self::Minimal),
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::Xhigh),
            "max" => Ok(Self::Max),
            _ => Err(()),
        }
    }
}

/// One failed attempt: the classified error plus the provider's `Retry-After`, if it sent one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttemptFailure {
    /// The classified failure.
    pub error: AiError,
    /// `Retry-After`, already clamped to a finite positive value.
    pub retry_after: Option<Duration>,
}

impl AttemptFailure {
    /// A failure without a `Retry-After`.
    pub fn new(error: AiError) -> Self {
        Self {
            error,
            retry_after: None,
        }
    }

    /// Whether this failure stopped an empty, truncated answer rather than an HTTP error.
    pub fn is_truncated(&self) -> bool {
        self.error.kind == AiErrorKind::Malformed && self.error.message.contains("truncated")
    }
}

impl From<AiError> for AttemptFailure {
    fn from(error: AiError) -> Self {
        Self::new(error)
    }
}

/// Everything the policy reads from settings, resolved once.
#[derive(Debug, Clone)]
pub struct PolicyConfig {
    /// `config.num_retries`.
    pub num_retries: u32,
    /// `config.retry_same_model_on_timeout`.
    pub retry_same_model_on_timeout: bool,
    /// `config.retry_same_model_on_length`.
    pub retry_same_model_on_length: bool,
    /// First backoff step.
    pub base_delay: Duration,
    /// Backoff ceiling.
    pub max_delay: Duration,
    /// Jitter as a fraction of the step (`0.0` disables it).
    pub jitter: f64,
    /// `config.fallback_models`.
    pub fallback_models: Vec<String>,
    /// `config.fallback_models_on_model_not_found`.
    pub fallback_on_model_not_found: bool,
    /// `config.max_output_tokens`.
    pub max_output_tokens: Option<u32>,
    /// `config.reasoning_effort`.
    pub reasoning_effort: Option<String>,
    /// `config.additional_reasoning_effort_models`.
    pub additional_reasoning_models: Vec<String>,
    /// `config.no_temperature_models`.
    pub no_temperature_models: Vec<String>,
    /// `config.custom_reasoning_model`.
    pub custom_reasoning_model: bool,
    /// `config.add_user_to_requests`.
    pub add_user_to_requests: bool,
    /// `litellm.add_session_id_to_requests`.
    pub add_session_id_to_requests: bool,
    /// `config.enable_claude_*_thinking` and the budgets.
    pub thinking: ClaudeThinking,
    /// `config.claude_extended_thinking_models_override`.
    pub claude_extended_thinking_models: Vec<String>,
    /// `config.claude_adaptive_thinking_models_override`.
    pub claude_adaptive_thinking_models: Vec<String>,
    /// `config.seed`.
    pub seed: Option<i64>,
    /// `config.ai_timeout`.
    pub timeout: Duration,
    /// `litellm.extra_body`.
    pub extra_body: Option<Value>,
}

impl PolicyConfig {
    /// Resolve the policy from a settings snapshot.
    pub fn from_settings(settings: &LlmSettings) -> Self {
        Self {
            num_retries: settings.num_retries(),
            retry_same_model_on_timeout: settings.retry_same_model_on_timeout(),
            retry_same_model_on_length: settings.retry_same_model_on_length(),
            base_delay: DEFAULT_BASE_DELAY,
            max_delay: DEFAULT_MAX_DELAY,
            jitter: 0.5,
            fallback_models: settings.fallback_models(),
            fallback_on_model_not_found: settings.fallback_on_model_not_found(),
            max_output_tokens: settings.max_output_tokens(),
            reasoning_effort: settings.reasoning_effort(),
            additional_reasoning_models: settings.additional_reasoning_effort_models(),
            no_temperature_models: settings.no_temperature_models(),
            custom_reasoning_model: settings.custom_reasoning_model(),
            add_user_to_requests: settings.add_user_to_requests(),
            add_session_id_to_requests: settings.add_session_id_to_requests(),
            thinking: settings.claude_thinking(),
            claude_extended_thinking_models: settings.claude_extended_thinking_models(),
            claude_adaptive_thinking_models: settings.claude_adaptive_thinking_models(),
            seed: settings.seed(),
            timeout: settings.ai_timeout(),
            extra_body: settings.extra_body(),
        }
    }

    /// A configuration whose retries wait milliseconds, for tests.
    pub fn without_delays(mut self) -> Self {
        self.base_delay = Duration::from_millis(1);
        self.max_delay = Duration::from_millis(2);
        self.jitter = 0.0;
        self
    }
}

/// The shared request policy.
#[derive(Debug)]
pub struct Policy {
    config: PolicyConfig,
    rejected_temperature: Mutex<BTreeSet<String>>,
    process_session_id: String,
    clock_nanos: Mutex<u64>,
}

impl Policy {
    /// Build a policy from a resolved configuration.
    pub fn new(config: PolicyConfig) -> Self {
        Self {
            config,
            rejected_temperature: Mutex::new(BTreeSet::new()),
            process_session_id: short_id(),
            clock_nanos: Mutex::new(0),
        }
    }

    /// Build the policy from a settings snapshot.
    pub fn from_settings(settings: &LlmSettings) -> Self {
        Self::new(PolicyConfig::from_settings(settings))
    }

    /// The configuration this policy applies.
    pub fn config(&self) -> &PolicyConfig {
        &self.config
    }

    /// The model chain: the configured primary followed by `config.fallback_models`.
    pub fn model_chain(&self, primary: &str) -> Vec<String> {
        let mut chain = vec![primary.to_string()];
        for model in &self.config.fallback_models {
            let model = model.trim();
            if !model.is_empty() && !chain.iter().any(|existing| existing == model) {
                chain.push(model.to_string());
            }
        }
        chain
    }

    /// Same-model attempts allowed for one failure.
    ///
    /// Mirrors Python's stop condition: `config.num_retries` retries for a rejected request,
    /// one retry for a timeout when `retry_same_model_on_timeout` is on, one for a truncated
    /// answer when `retry_same_model_on_length` is on, and none for anything else.
    pub fn max_attempts(&self, failure: &AttemptFailure) -> u32 {
        if failure.is_truncated() {
            return if self.config.retry_same_model_on_length { 2 } else { 1 };
        }
        match failure.error.kind {
            AiErrorKind::Timeout => {
                if self.config.retry_same_model_on_timeout {
                    REJECTED_MODEL_RETRIES
                } else {
                    1
                }
            }
            AiErrorKind::RateLimited | AiErrorKind::Server | AiErrorKind::Transport => {
                self.config.num_retries.saturating_add(1)
            }
            _ => 1,
        }
    }

    /// Time to wait before attempt `attempt + 1` of the same model.
    ///
    /// A rejected request waits the provider's `Retry-After` (at most [`MAX_RETRY_AFTER`]) or an
    /// exponential step with jitter; a timeout or a truncated answer is replayed at once, as in
    /// Python.
    pub fn retry_delay(&self, failure: &AttemptFailure, attempt: u32) -> Duration {
        let rejected = matches!(
            failure.error.kind,
            AiErrorKind::RateLimited | AiErrorKind::Server | AiErrorKind::Transport
        );
        if !rejected {
            return Duration::ZERO;
        }
        if let Some(retry_after) = failure.retry_after.filter(|delay| *delay <= MAX_RETRY_AFTER) {
            return retry_after;
        }
        let exponent = attempt.saturating_sub(1).min(16);
        let step = self
            .config
            .base_delay
            .saturating_mul(1u32 << exponent)
            .min(self.config.max_delay);
        self.with_jitter(step)
    }

    fn with_jitter(&self, step: Duration) -> Duration {
        if self.config.jitter <= 0.0 || step.is_zero() {
            return step;
        }
        let mut counter = match self.clock_nanos.lock() {
            Ok(counter) => counter,
            Err(poisoned) => poisoned.into_inner(),
        };
        *counter = counter.wrapping_add(1);
        let noise = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.subsec_nanos() as u64)
            .unwrap_or(0)
            .wrapping_add(counter.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let fraction = (noise % 1_000) as f64 / 1_000.0;
        let scaled = step.as_secs_f64() * (1.0 + self.config.jitter * fraction);
        Duration::from_secs_f64(scaled.min(self.config.max_delay.as_secs_f64()))
    }

    /// Whether the fallback chain may answer this failure with the next model.
    ///
    /// Python retries the next model for any `openai.APIError` or timeout. The port never falls
    /// back for [`AiErrorKind::Unsupported`], because that is the configured backend missing from
    /// this build (D3), and honours `fallback_models_on_model_not_found` for a missing model.
    pub fn should_fallback(&self, failure: &AttemptFailure) -> bool {
        if failure.error.kind == AiErrorKind::Unsupported {
            return false;
        }
        if is_model_not_found(&failure.error) {
            return self.config.fallback_on_model_not_found;
        }
        true
    }

    /// Whether a `temperature` rejection should be retried once without the parameter.
    pub fn should_retry_without_temperature(&self, failure: &AttemptFailure, has_temperature: bool) -> bool {
        has_temperature
            && failure.error.kind == AiErrorKind::BadRequest
            && crate::error::is_unsupported_parameter(&failure.error)
    }

    /// Record that `model` rejected `temperature`, so later calls omit it.
    pub fn note_temperature_rejection(&self, model: &str) {
        if let Ok(mut rejected) = self.rejected_temperature.lock() {
            rejected.insert(model.to_ascii_lowercase());
        }
    }

    /// Drop the learned rejections, so a probe starts over.
    pub fn clear_temperature_rejections(&self) {
        if let Ok(mut rejected) = self.rejected_temperature.lock() {
            rejected.clear();
        }
    }

    /// Whether `temperature` may be sent to `model`.
    pub fn temperature_allowed(&self, model: &str) -> bool {
        if self.config.custom_reasoning_model {
            return false;
        }
        if is_adaptive_claude_model(model) {
            return false;
        }
        if let Ok(rejected) = self.rejected_temperature.lock()
            && rejected.iter().any(|candidate| self.model_matches(model, candidate))
        {
            return false;
        }
        !self
            .config
            .no_temperature_models
            .iter()
            .any(|candidate| self.model_matches(model, candidate))
    }

    fn model_matches(&self, model: &str, candidate: &str) -> bool {
        let model = model.trim().to_ascii_lowercase();
        let candidate = candidate.trim().to_ascii_lowercase();
        if candidate.is_empty() {
            return false;
        }
        if model == candidate || model.ends_with(&format!("/{candidate}")) {
            return true;
        }
        // OpenRouter routing shortcuts suffix the model id; match the base id too.
        matches!(model.rsplit_once(':'), Some((base, "nitro" | "floor")) if base == candidate || base.ends_with(&format!("/{candidate}")))
    }

    /// The reasoning effort to send for `model`, if any.
    pub fn reasoning_effort_for(&self, model: &str, requested: Option<&str>) -> Option<ReasoningEffort> {
        let explicit = requested.map(str::trim).filter(|value| !value.is_empty());
        if let Some(explicit) = explicit {
            match ReasoningEffort::from_str(explicit) {
                Ok(effort) => return Some(effort),
                Err(()) => {
                    tracing::warn!(
                        effort = %explicit,
                        "invalid reasoning_effort in request params; using the config default"
                    );
                }
            }
        }
        let configured = self
            .config
            .reasoning_effort
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())?;
        let supported = is_reasoning_model(model)
            || self
                .config
                .additional_reasoning_models
                .iter()
                .any(|candidate| self.model_matches(model, candidate));
        if !supported {
            return None;
        }
        match ReasoningEffort::from_str(configured) {
            Ok(effort) => Some(effort),
            Err(()) => {
                tracing::warn!(effort = %configured, "invalid config.reasoning_effort; using medium");
                Some(ReasoningEffort::Medium)
            }
        }
    }

    /// Prepare a request for one attempt against `provider`.
    ///
    /// Fill in `temperature`, the output cap, the `user`/session fields, reasoning effort, the
    /// seed and any provider-specific thinking controls, in that order. Everything lands in the
    /// request itself so a backend only formats a body.
    pub fn shape(&self, request: &mut ChatRequest, provider: &str) -> Result<(), AiError> {
        if !request.params.is_object() {
            request.params = Value::Object(serde_json::Map::new());
        }
        let params_snapshot = request.params.clone();
        let params = RequestParams::new(&params_snapshot);

        if params.u32("timeout_seconds").is_none() {
            set_param(request, "timeout_seconds", json!(self.config.timeout.as_secs()));
        }
        self.apply_attribution(request, &params);
        let thinking_active = self.apply_thinking(request, provider)?;
        self.apply_sampling(request, provider, &params, thinking_active)?;
        self.apply_extra_body(request);
        Ok(())
    }

    fn apply_attribution(&self, request: &mut ChatRequest, params: &RequestParams<'_>) {
        let explicit_user = params.str("user").map(str::to_string);
        let user = explicit_user.or_else(|| {
            if !self.config.add_user_to_requests {
                return None;
            }
            user_field(params.command(), params.pr_url())
        });
        if let Some(user) = user {
            set_param(request, "user", Value::String(user));
        }

        let explicit_session = params.str("session_id").map(str::to_string);
        let session = explicit_session.or_else(|| {
            if !self.config.add_session_id_to_requests {
                return None;
            }
            Some(session_id(params.pr_url(), &self.process_session_id))
        });
        if let Some(session) = session {
            set_param(request, "session_id", Value::String(session));
        }
    }

    fn apply_thinking(&self, request: &mut ChatRequest, provider: &str) -> Result<bool, AiError> {
        let thinking = self.config.thinking;
        let model = request.model.clone();
        let params_snapshot = request.params.clone();
        let params = RequestParams::new(&params_snapshot);
        let backend = match provider {
            "anthropic" => "anthropic",
            "bedrock" => "bedrock",
            _ => return Ok(false),
        };
        if params.thinking(backend).is_some() {
            return Ok(true);
        }
        let listed_adaptive = self
            .config
            .claude_adaptive_thinking_models
            .iter()
            .any(|candidate| self.model_matches(&model, candidate));
        let listed_extended = self
            .config
            .claude_extended_thinking_models
            .iter()
            .any(|candidate| self.model_matches(&model, candidate));
        let adaptive_model = listed_adaptive || is_adaptive_claude_model(&model);
        if thinking.adaptive && adaptive_model {
            set_param(request, &format!("{backend}.thinking"), json!({"type": "adaptive"}));
            // Adaptive models take the effort directly; there is no model-support probe, because
            // the effort is what the caller or `config.reasoning_effort` asked for.
            let effort = params
                .str("reasoning_effort")
                .and_then(|value| value.parse::<ReasoningEffort>().ok())
                .or_else(|| {
                    self.config
                        .reasoning_effort
                        .as_deref()
                        .and_then(|value| value.parse::<ReasoningEffort>().ok())
                });
            if let Some(effort) = effort.filter(|effort| {
                matches!(
                    effort,
                    ReasoningEffort::Low
                        | ReasoningEffort::Medium
                        | ReasoningEffort::High
                        | ReasoningEffort::Xhigh
                        | ReasoningEffort::Max
                )
            }) {
                set_param(
                    request,
                    &format!("{backend}.output_config"),
                    json!({"effort": effort.as_str()}),
                );
            }
            // Adaptive models reject sampling parameters.
            request.temperature = None;
            return Ok(true);
        }
        if !thinking.extended || adaptive_model {
            return Ok(false);
        }
        if !(listed_extended || is_claude_model(&model)) {
            return Ok(false);
        }
        if thinking.budget_tokens == 0 || thinking.max_output_tokens < thinking.budget_tokens {
            return Err(AiError::new(
                provider,
                AiErrorKind::BadRequest,
                format!(
                    "extended_thinking_max_output_tokens ({}) must be a positive value at least \
                     extended_thinking_budget_tokens ({})",
                    thinking.max_output_tokens, thinking.budget_tokens
                ),
            ));
        }
        set_param(
            request,
            &format!("{backend}.thinking"),
            json!({"type": "enabled", "budget_tokens": thinking.budget_tokens}),
        );
        request.max_tokens = Some(thinking.max_output_tokens);
        // Thinking requires temperature 1 on the Anthropic API.
        request.temperature = Some(1.0);
        Ok(true)
    }

    fn apply_sampling(
        &self,
        request: &mut ChatRequest,
        provider: &str,
        params: &RequestParams<'_>,
        thinking_active: bool,
    ) -> Result<(), AiError> {
        let model = request.model.clone();
        let thinking = thinking_active && self.config.thinking.extended && matches!(provider, "anthropic" | "bedrock");

        if request.max_tokens.is_none() {
            request.max_tokens = self.resolve_max_tokens(&model, provider);
        }
        if request.max_tokens.is_none() && matches!(provider, "anthropic" | "bedrock") {
            // The Messages and Converse APIs need a cap; the Python handler's Claude path always
            // sends one.
            request.max_tokens = Some(DEFAULT_ANTHROPIC_MAX_TOKENS);
        }

        if request.temperature.is_none() && !thinking {
            if params.no_temperature() {
                // The caller asked for no temperature at all.
            } else if self.temperature_allowed(&model) {
                request.temperature = Some(DEFAULT_TEMPERATURE);
            }
        }
        if params.no_temperature() {
            request.temperature = None;
        }

        if let Some(seed) = self.config.seed {
            let temperature = request.temperature.unwrap_or(0.0);
            if temperature > 0.0 {
                return Err(AiError::new(
                    provider,
                    AiErrorKind::BadRequest,
                    format!("seed {seed} is not supported with temperature {temperature} > 0"),
                ));
            }
            set_param(request, "seed", json!(seed));
        }

        if let Some(effort) = self.reasoning_effort_for(&model, params.str("reasoning_effort")) {
            set_param(request, "reasoning_effort", Value::String(effort.as_str().to_string()));
        }
        Ok(())
    }

    fn resolve_max_tokens(&self, model: &str, provider: &str) -> Option<u32> {
        let thinking = self.config.thinking;
        if thinking.extended
            && matches!(provider, "anthropic" | "bedrock")
            && is_claude_model(model)
            && thinking.max_output_tokens > 0
        {
            return Some(thinking.max_output_tokens);
        }
        self.config.max_output_tokens
    }

    fn apply_extra_body(&self, request: &mut ChatRequest) {
        if let Some(extra) = &self.config.extra_body {
            set_param(request, "extra_body", extra.clone());
        }
    }

    /// The timeout for one attempt, honouring a per-call override.
    ///
    /// [`Policy::shape`] writes the configured `config.ai_timeout` into the request, so a backend
    /// reads one value and never reaches for settings.
    pub fn timeout(&self, request: &ChatRequest) -> Duration {
        RequestParams::new(&request.params)
            .u32("timeout_seconds")
            .filter(|seconds| *seconds > 0)
            .map(|seconds| Duration::from_secs(u64::from(seconds)))
            .unwrap_or(self.config.timeout)
    }
}

/// The OpenAI-compatible `user` field: a compact JSON string of the command and PR URL.
///
/// Python caps `command` at 30 and `pr_url` at 200 characters before serializing, so the result
/// stays valid JSON under 256 characters.
pub fn user_field(command: Option<&str>, pr_url: Option<&str>) -> Option<String> {
    let mut object = serde_json::Map::new();
    if let Some(command) = command.map(str::trim).filter(|value| !value.is_empty()) {
        object.insert("command".to_string(), Value::String(cap_chars(command, 30)));
    }
    if let Some(pr_url) = pr_url.map(str::trim).filter(|value| !value.is_empty()) {
        object.insert("pr_url".to_string(), Value::String(cap_chars(pr_url, 200)));
    }
    if object.is_empty() {
        return None;
    }
    serde_json::to_string(&Value::Object(object)).ok()
}

/// A stable session id for a PR URL, or `fallback` when the caller has no PR context.
///
/// Python normalizes the URL into a slug, appends a 16-character digest of the raw value and
/// keeps the whole id under 128 characters, so unrelated PRs never share a session.
pub fn session_id(pr_url: Option<&str>, fallback: &str) -> String {
    let Some(pr_url) = pr_url.map(str::trim).filter(|value| !value.is_empty()) else {
        return fallback.to_string();
    };
    let raw = strip_url_noise(pr_url);
    let slug = normalize_slug(&raw);
    if slug.is_empty() {
        return fallback.to_string();
    }
    let digest = digest16(&raw);
    let budget = 128usize.saturating_sub("pr-agent-".len() + digest.len() + 1);
    let slug: String = slug.chars().take(budget).collect();
    let slug = slug.trim_end_matches(['-', '_']).to_string();
    format!("pr-agent-{slug}-{digest}")
}

/// Everything after the scheme's `//`, minus query, fragment and userinfo.
fn strip_url_noise(pr_url: &str) -> String {
    let after_scheme = match pr_url.split_once("://") {
        Some((_, rest)) => rest,
        None => pr_url,
    };
    let cut = after_scheme.find(['?', '#']).unwrap_or(after_scheme.len());
    let mut raw = &after_scheme[..cut];
    if let Some((_, host_and_path)) = raw.rsplit_once('@') {
        raw = host_and_path;
    }
    raw.to_string()
}

fn normalize_slug(raw: &str) -> String {
    let mut slug = String::with_capacity(raw.len());
    let mut last_was_dash = false;
    for character in raw.chars() {
        if character.is_ascii_alphanumeric() || character == '_' || character == '-' {
            slug.push(character.to_ascii_lowercase());
            last_was_dash = character == '-';
        } else if !last_was_dash {
            slug.push('-');
            last_was_dash = true;
        }
    }
    slug.trim_matches(['-', '_']).to_string()
}

fn digest16(value: &str) -> String {
    use sha2::{Digest, Sha256};

    let digest = Sha256::digest(value.as_bytes());
    // Python keeps the first 16 hex characters of the hex digest, which is the first 8 bytes.
    let head = digest
        .get(..8)
        .and_then(|bytes| bytes.try_into().ok())
        .map(u64::from_be_bytes)
        .unwrap_or(0);
    format!("{head:016x}")
}

fn short_id() -> String {
    let uuid = uuid::Uuid::new_v4().simple().to_string();
    format!("pr-agent-{}", &uuid[..16])
}

fn cap_chars(value: &str, max: usize) -> String {
    value.chars().take(max).collect()
}

fn set_param(request: &mut ChatRequest, dotted: &str, value: Value) {
    if !request.params.is_object() {
        request.params = Value::Object(serde_json::Map::new());
    }
    let mut current = &mut request.params;
    let mut segments = dotted.split('.').peekable();
    while let Some(segment) = segments.next() {
        if !current.is_object() {
            *current = Value::Object(serde_json::Map::new());
        }
        let Some(map) = current.as_object_mut() else {
            return;
        };
        if segments.peek().is_none() {
            map.insert(segment.to_string(), value);
            return;
        }
        current = map
            .entry(segment.to_string())
            .or_insert_with(|| Value::Object(serde_json::Map::new()));
    }
}

/// Merge the system messages into the last user message.
///
/// `config.custom_reasoning_model` disables system messages, matching Python's
/// `_uses_user_message_only` path.
pub fn hoist_system_into_user(messages: Vec<ChatMessage>) -> Vec<ChatMessage> {
    if !messages.iter().any(|message| message.role == Role::System) {
        return messages;
    }
    let mut system = Vec::new();
    let mut rest = Vec::new();
    for message in messages {
        if message.role == Role::System {
            system.push(message.content);
        } else {
            rest.push(message);
        }
    }
    if rest.is_empty() {
        return vec![ChatMessage::user(system.join("\n\n"))];
    }
    let prefix = system.join("\n\n");
    let last_user = rest.iter().rposition(|message| message.role == Role::User);
    match last_user {
        Some(index) => {
            rest[index].content = format!("{prefix}\n\n{}", rest[index].content);
        }
        None => rest.insert(0, ChatMessage::user(prefix)),
    }
    rest
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;

    use crate::testkit::JsonSettings;

    use super::*;

    fn make_policy(value: Value) -> Policy {
        Policy::new(PolicyConfig::from_settings(&LlmSettings::new(Arc::new(JsonSettings::new(value)))).without_delays())
    }

    fn make_request(model: &str) -> ChatRequest {
        ChatRequest::new(model, vec![ChatMessage::system("sys"), ChatMessage::user("hi")])
    }

    #[test]
    fn retry_attempts_follow_the_python_stop_condition() {
        let policy = make_policy(json!({"config": {"num_retries": 3}}));
        let rejected = AttemptFailure::new(AiError::new("openai", AiErrorKind::RateLimited, "slow down"));
        assert_eq!(policy.max_attempts(&rejected), 4);
        let auth = AttemptFailure::new(AiError::new("openai", AiErrorKind::Auth, "bad key"));
        assert_eq!(policy.max_attempts(&auth), 1);
        let timeout = AttemptFailure::new(AiError::new("openai", AiErrorKind::Timeout, "timeout"));
        assert_eq!(policy.max_attempts(&timeout), 2);
    }

    #[test]
    fn timeouts_are_not_retried_when_the_operator_disables_it() {
        let policy = make_policy(json!({"config": {"retry_same_model_on_timeout": false}}));
        let timeout = AttemptFailure::new(AiError::new("openai", AiErrorKind::Timeout, "timeout"));
        assert_eq!(policy.max_attempts(&timeout), 1);
    }

    #[test]
    fn retry_after_wins_and_timeouts_wait_nothing() {
        let policy = make_policy(json!({"config": {}}));
        let rejected = AttemptFailure {
            error: AiError::new("openai", AiErrorKind::RateLimited, "slow"),
            retry_after: Some(Duration::from_secs(5)),
        };
        assert_eq!(policy.retry_delay(&rejected, 1), Duration::from_secs(5));
        let timeout = AttemptFailure::new(AiError::new("openai", AiErrorKind::Timeout, "timeout"));
        assert_eq!(policy.retry_delay(&timeout, 2), Duration::ZERO);
        let long = AttemptFailure {
            error: AiError::new("openai", AiErrorKind::Server, "boom"),
            retry_after: Some(Duration::from_secs(600)),
        };
        assert!(policy.retry_delay(&long, 1) <= policy.config().max_delay);
    }

    #[test]
    fn backoff_grows_exponentially_and_stops_at_the_ceiling() {
        let policy = Policy::new(PolicyConfig {
            num_retries: 4,
            retry_same_model_on_timeout: true,
            retry_same_model_on_length: false,
            base_delay: Duration::from_secs(1),
            max_delay: Duration::from_secs(20),
            jitter: 0.0,
            fallback_models: Vec::new(),
            fallback_on_model_not_found: true,
            max_output_tokens: None,
            reasoning_effort: None,
            additional_reasoning_models: Vec::new(),
            no_temperature_models: Vec::new(),
            custom_reasoning_model: false,
            add_user_to_requests: false,
            add_session_id_to_requests: false,
            thinking: ClaudeThinking::default(),
            claude_extended_thinking_models: Vec::new(),
            claude_adaptive_thinking_models: Vec::new(),
            seed: None,
            timeout: Duration::from_secs(120),
            extra_body: None,
        });
        let failure = AttemptFailure::new(AiError::new("openai", AiErrorKind::Server, "boom"));
        assert_eq!(policy.retry_delay(&failure, 1), Duration::from_secs(1));
        assert_eq!(policy.retry_delay(&failure, 2), Duration::from_secs(2));
        assert_eq!(policy.retry_delay(&failure, 3), Duration::from_secs(4));
        assert_eq!(policy.retry_delay(&failure, 9), Duration::from_secs(20));
    }

    #[test]
    fn fallbacks_skip_unsupported_but_honour_model_not_found_setting() {
        let policy = make_policy(json!({"config": {}}));
        let unsupported = AttemptFailure::new(AiError::new("settings", AiErrorKind::Unsupported, "nope"));
        assert!(!policy.should_fallback(&unsupported));
        let missing = AttemptFailure::new(AiError::new("openai", AiErrorKind::BadRequest, "model not found"));
        assert!(policy.should_fallback(&missing));
        let strict = make_policy(json!({"config": {"fallback_models_on_model_not_found": false}}));
        assert!(!strict.should_fallback(&missing));
    }

    #[test]
    fn temperature_is_dropped_for_listed_and_adaptive_models() {
        let policy = make_policy(json!({"config": {"no_temperature_models": ["o3-mini"]}}));
        assert!(!policy.temperature_allowed("o3-mini"));
        assert!(!policy.temperature_allowed("azure/openai/o3-mini"));
        assert!(!policy.temperature_allowed("claude-opus-4-7"));
        assert!(policy.temperature_allowed("gpt-4o-mini"));
        policy.note_temperature_rejection("gpt-4o-mini");
        assert!(!policy.temperature_allowed("gpt-4o-mini"));
        policy.clear_temperature_rejections();
        assert!(policy.temperature_allowed("gpt-4o-mini"));
    }

    #[test]
    fn shaping_sets_defaults_and_attribution() {
        let policy = make_policy(
            json!({"config": {"add_user_to_requests": true}, "litellm": {"add_session_id_to_requests": true}}),
        );
        let mut request = make_request("gpt-4o-mini");
        request.params = json!({"context": {"command": "review", "pr_url": "https://github.com/o/r/pull/7"}});
        policy.shape(&mut request, "openai").unwrap();
        assert_eq!(request.temperature, Some(DEFAULT_TEMPERATURE));
        let user = request.params.get("user").unwrap().as_str().unwrap();
        assert!(user.contains("\"command\":\"review\""));
        let session = request.params.get("session_id").unwrap().as_str().unwrap();
        assert!(session.starts_with("pr-agent-github-com-o-r-pull-7-"), "{session}");
        assert!(session.len() <= 128);
    }

    #[test]
    fn attribution_is_off_by_default() {
        let policy = make_policy(json!({"config": {}}));
        let mut request = make_request("gpt-4o-mini");
        policy.shape(&mut request, "openai").unwrap();
        assert!(request.params.get("user").is_none());
        assert!(request.params.get("session_id").is_none());
    }

    #[test]
    fn max_tokens_is_floored_and_required_for_anthropic() {
        let policy = make_policy(json!({"config": {"max_output_tokens": 128}}));
        let mut request = make_request("claude-sonnet-4-6");
        policy.shape(&mut request, "anthropic").unwrap();
        assert_eq!(request.max_tokens, Some(4096));
    }

    #[test]
    fn seed_conflicting_with_temperature_is_rejected() {
        let policy = make_policy(json!({"config": {"seed": 7}}));
        let mut request = make_request("gpt-4o-mini");
        let error = policy.shape(&mut request, "openai").unwrap_err();
        assert_eq!(error.kind, AiErrorKind::BadRequest);
        let mut request = make_request("gpt-4o-mini");
        request.temperature = Some(0.0);
        policy.shape(&mut request, "openai").unwrap();
        assert_eq!(request.params.get("seed").unwrap(), &json!(7));
    }

    #[test]
    fn reasoning_effort_only_reaches_reasoning_models_or_listed_ids() {
        let policy = make_policy(json!({"config": {"reasoning_effort": "high"}}));
        assert_eq!(policy.reasoning_effort_for("gpt-5.1", None).unwrap().as_str(), "high");
        assert!(policy.reasoning_effort_for("gpt-4o-mini", None).is_none());
        assert_eq!(
            policy
                .reasoning_effort_for("gpt-4o-mini", Some("low"))
                .unwrap()
                .as_str(),
            "low"
        );
        let listed = make_policy(json!({"config": {
            "additional_reasoning_effort_models": ["some-model"],
            "reasoning_effort": "max"
        }}));
        assert_eq!(
            listed.reasoning_effort_for("openai/some-model", None).unwrap().as_str(),
            "max"
        );
    }

    #[test]
    fn invalid_reasoning_effort_falls_back_to_medium() {
        let policy = make_policy(json!({"config": {"reasoning_effort": "turbo"}}));
        assert_eq!(
            policy.reasoning_effort_for("gpt-5", None).unwrap(),
            ReasoningEffort::Medium
        );
    }

    #[test]
    fn adaptive_thinking_replaces_the_output_cap_and_drops_temperature() {
        let policy =
            make_policy(json!({"config": {"enable_claude_adaptive_thinking": true, "reasoning_effort": "high"}}));
        let mut request = make_request("claude-opus-4-7");
        policy.shape(&mut request, "anthropic").unwrap();
        assert!(request.temperature.is_none());
        assert_eq!(request.params["anthropic"]["thinking"]["type"], json!("adaptive"));
        assert_eq!(request.params["anthropic"]["output_config"]["effort"], json!("high"));
    }

    #[test]
    fn extended_thinking_sets_the_budget_and_the_temperature() {
        let policy = make_policy(json!({"config": {
            "enable_claude_extended_thinking": true,
            "extended_thinking_budget_tokens": 2048,
            "extended_thinking_max_output_tokens": 4096,
            "max_output_tokens": 9000
        }}));
        let mut request = make_request("claude-sonnet-4-6");
        policy.shape(&mut request, "anthropic").unwrap();
        assert_eq!(request.temperature, Some(1.0));
        assert_eq!(request.max_tokens, Some(4096));
        assert_eq!(request.params["anthropic"]["thinking"]["budget_tokens"], json!(2048));
    }

    #[test]
    fn an_invalid_extended_thinking_budget_is_a_configuration_error() {
        let policy = make_policy(json!({"config": {
            "enable_claude_extended_thinking": true,
            "extended_thinking_budget_tokens": 8192,
            "extended_thinking_max_output_tokens": 4096
        }}));
        let mut request = make_request("claude-sonnet-4-6");
        assert_eq!(
            policy.shape(&mut request, "anthropic").unwrap_err().kind,
            AiErrorKind::BadRequest
        );
    }

    #[test]
    fn custom_reasoning_models_lose_temperature_and_system_messages() {
        let policy = make_policy(json!({"config": {"custom_reasoning_model": true}}));
        let mut request = make_request("deepseek-reasoner");
        policy.shape(&mut request, "openai").unwrap();
        assert!(request.temperature.is_none());
        let messages = hoist_system_into_user(request.messages);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content, "sys\n\nhi");
    }

    #[test]
    fn model_chain_deduplicates_fallbacks() {
        let policy = make_policy(json!({"config": {"fallback_models": ["gpt-6-luna", "gpt-6-luna", "other"]}}));
        assert_eq!(
            policy.model_chain("gpt-6.1-sol"),
            vec!["gpt-6.1-sol", "gpt-6-luna", "other"]
        );
    }

    #[test]
    fn session_ids_differ_per_pull_request_and_share_a_prefix() {
        let a = session_id(Some("https://github.com/o/r/pull/1"), "fallback");
        let b = session_id(Some("https://github.com/o/r/pull/2"), "fallback");
        assert_ne!(a, b);
        assert!(a.starts_with("pr-agent-github-com-o-r-pull-1-"));
        assert_eq!(session_id(None, "fallback"), "fallback");
    }

    #[test]
    fn user_field_caps_values_before_serializing() {
        let long = "x".repeat(400);
        let user = user_field(Some("review"), Some(&long)).unwrap();
        assert!(user.len() <= 256, "{}", user.len());
        assert!(user.ends_with("\"}"), "{user}");
        assert!(user_field(None, None).is_none());
    }
}
