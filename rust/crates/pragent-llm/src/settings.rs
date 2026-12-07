//! Settings the crate reads, resolved once per request through [`SettingsView`].
//!
//! Every key below exists in `pr_agent/settings/configuration.toml` or
//! `pr_agent/settings/.secrets_template.toml`; the crate invents no key of its own. Values are
//! read through the port so a repository override, an environment override or a request-scoped
//! snapshot all resolve the same way, and the crate never touches `std::env` directly.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use pragent_core::llm::{AiError, AiErrorKind};
use pragent_core::ports::SettingsView;

/// Smallest output cap honoured, because a smaller one can leave no room for the answer when
/// reasoning is enabled (`MIN_MAX_OUTPUT_TOKENS` in the Python handler).
pub const MIN_MAX_OUTPUT_TOKENS: u32 = 4096;

/// Default `config.num_retries` (`DEFAULT_NUM_RETRIES` in the Python handler).
pub const DEFAULT_NUM_RETRIES: u32 = 4;

/// Highest `config.num_retries` honoured (`MAX_CONFIG_NUM_RETRIES`).
pub const MAX_CONFIG_NUM_RETRIES: u32 = 10;

/// Default `config.ai_timeout` in seconds.
pub const DEFAULT_AI_TIMEOUT_SECONDS: u64 = 120;

/// Default Anthropic `max_tokens`, which the Messages API requires on every request.
pub const DEFAULT_ANTHROPIC_MAX_TOKENS: u32 = 4096;

/// A credential that must never reach a log line, an error message or a fixture.
///
/// `Debug` prints a placeholder, so a `{:?}` of a request, a route or an error cannot leak it.
#[derive(Clone, PartialEq, Eq)]
pub struct Secret(String);

impl Secret {
    /// Wrap a credential value.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// The credential, for the HTTP request that needs it.
    pub fn expose(&self) -> &str {
        &self.0
    }

    /// Whether the credential is present but blank.
    pub fn is_empty(&self) -> bool {
        self.0.trim().is_empty()
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Secret([redacted])")
    }
}

/// Claude reasoning controls from `[config]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ClaudeThinking {
    /// `config.enable_claude_extended_thinking`.
    pub extended: bool,
    /// `config.enable_claude_adaptive_thinking`.
    pub adaptive: bool,
    /// `config.extended_thinking_budget_tokens`.
    pub budget_tokens: u32,
    /// `config.extended_thinking_max_output_tokens`.
    pub max_output_tokens: u32,
}

/// OpenAI-compatible endpoint settings, used by OpenAI, Azure, OpenRouter-compatible gateways and
/// any custom `OPENAI.API_BASE`.
#[derive(Debug, Clone, Default)]
pub struct OpenAiSettings {
    /// `openai.key` / `OPENAI.KEY`.
    pub key: Option<Secret>,
    /// `openai.api_base` / `OPENAI.API_BASE`.
    pub api_base: Option<String>,
    /// `openai.api_type` (`azure` selects the deployment path).
    pub api_type: Option<String>,
    /// `openai.api_version`, required by Azure.
    pub api_version: Option<String>,
    /// `openai.deployment_id`, used by the Azure path.
    pub deployment_id: Option<String>,
    /// `openai.org`, sent as `OpenAI-Organization`.
    pub organization: Option<String>,
}

/// Anthropic endpoint settings.
#[derive(Debug, Clone, Default)]
pub struct AnthropicSettings {
    /// `anthropic.key`.
    pub key: Option<Secret>,
    /// `anthropic.api_base`.
    pub api_base: Option<String>,
    /// `anthropic.api_version`.
    pub api_version: Option<String>,
}

/// OpenRouter endpoint and routing settings.
#[derive(Debug, Clone, Default)]
pub struct OpenRouterSettings {
    /// `openrouter.key`.
    pub key: Option<Secret>,
    /// `openrouter.api_base`.
    pub api_base: Option<String>,
    /// `openrouter.provider_only`.
    pub provider_only: Vec<String>,
    /// `openrouter.provider_order`.
    pub provider_order: Vec<String>,
    /// `openrouter.allow_fallbacks`.
    pub allow_fallbacks: bool,
    /// `openrouter.reasoning_effort`; empty inherits `config.reasoning_effort`.
    pub reasoning_effort: Option<String>,
    /// `openrouter.reasoning_max_tokens`.
    pub reasoning_max_tokens: u32,
    /// `openrouter.max_tokens`.
    pub max_tokens: u32,
}

/// AWS settings for SigV4-signed Bedrock calls.
#[derive(Debug, Clone, Default)]
pub struct AwsSettings {
    /// `aws.AWS_ACCESS_KEY_ID`.
    pub access_key_id: Option<String>,
    /// `aws.AWS_SECRET_ACCESS_KEY`.
    pub secret_access_key: Option<Secret>,
    /// `aws.AWS_SESSION_TOKEN`.
    pub session_token: Option<Secret>,
    /// `aws.AWS_REGION_NAME`.
    pub region: Option<String>,
}

/// Google Cloud settings for Vertex AI.
#[derive(Debug, Clone, Default)]
pub struct VertexSettings {
    /// `vertexai.vertex_project`.
    pub project: Option<String>,
    /// `vertexai.vertex_location`.
    pub location: Option<String>,
    /// Path of the service-account JSON, from `google_application_credentials`.
    pub credentials_path: Option<String>,
    /// A bearer token supplied directly through settings, avoiding a JWT exchange.
    pub access_token: Option<Secret>,
}

/// One resolved settings snapshot for the model layer.
#[derive(Clone)]
pub struct LlmSettings {
    view: Arc<dyn SettingsView>,
}

impl fmt::Debug for LlmSettings {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LlmSettings")
            .field("view", &"<SettingsView>")
            .finish()
    }
}

impl LlmSettings {
    /// Wrap a settings view.
    pub fn new(view: Arc<dyn SettingsView>) -> Self {
        Self { view }
    }

    /// The settings view this snapshot reads.
    pub fn view(&self) -> Arc<dyn SettingsView> {
        Arc::clone(&self.view)
    }

    fn text(&self, path: &str) -> Option<String> {
        self.view
            .get_str(path)
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
    }

    fn number(&self, path: &str) -> Option<i64> {
        self.view.get_i64(path)
    }

    /// `config.model`, required: without it no backend can be selected.
    pub fn model(&self) -> Result<String, AiError> {
        self.text("config.model")
            .ok_or_else(|| AiError::new("settings", AiErrorKind::Unsupported, "config.model is not set"))
    }

    /// `config.fallback_models`, in order.
    pub fn fallback_models(&self) -> Vec<String> {
        self.view.get_string_list("config.fallback_models")
    }

    /// `config.fallback_models_on_model_not_found`, defaulting to true.
    ///
    /// The key is read but not shipped in `configuration.toml` yet: the Python tree is frozen for
    /// this wave, so the default applies until an operator sets it.
    pub fn fallback_on_model_not_found(&self) -> bool {
        self.view.get_bool_or("config.fallback_models_on_model_not_found", true)
    }

    /// `config.num_retries`, clamped to [`MAX_CONFIG_NUM_RETRIES`]; invalid values fall back.
    pub fn num_retries(&self) -> u32 {
        match self.number("config.num_retries") {
            None => DEFAULT_NUM_RETRIES,
            Some(value) if value < 0 => DEFAULT_NUM_RETRIES,
            Some(value) => u32::try_from(value)
                .unwrap_or(DEFAULT_NUM_RETRIES)
                .min(MAX_CONFIG_NUM_RETRIES),
        }
    }

    /// `config.retry_same_model_on_timeout`, default true.
    pub fn retry_same_model_on_timeout(&self) -> bool {
        self.view.get_bool_or("config.retry_same_model_on_timeout", true)
    }

    /// `config.retry_same_model_on_length`, default false.
    pub fn retry_same_model_on_length(&self) -> bool {
        self.view.get_bool_or("config.retry_same_model_on_length", false)
    }

    /// `config.ai_timeout` as the per-call request timeout.
    pub fn ai_timeout(&self) -> Duration {
        let seconds = self
            .number("config.ai_timeout")
            .and_then(|value| u64::try_from(value).ok())
            .filter(|value| *value > 0)
            .unwrap_or(DEFAULT_AI_TIMEOUT_SECONDS);
        Duration::from_secs(seconds)
    }

    /// `config.max_output_tokens`; `None` when unset or invalid, raised to the floor otherwise.
    pub fn max_output_tokens(&self) -> Option<u32> {
        let value = self.number("config.max_output_tokens")?;
        let value = u32::try_from(value).ok().filter(|value| *value > 0)?;
        Some(value.max(MIN_MAX_OUTPUT_TOKENS))
    }

    /// `config.reasoning_effort`; empty when the operator cleared it.
    pub fn reasoning_effort(&self) -> Option<String> {
        self.text("config.reasoning_effort")
    }

    /// `config.seed`, or `None` when unset/negative.
    pub fn seed(&self) -> Option<i64> {
        self.number("config.seed").filter(|value| *value >= 0)
    }

    /// `config.no_temperature_models`.
    pub fn no_temperature_models(&self) -> Vec<String> {
        self.view.get_string_list("config.no_temperature_models")
    }

    /// `config.additional_reasoning_effort_models`.
    pub fn additional_reasoning_effort_models(&self) -> Vec<String> {
        self.view.get_string_list("config.additional_reasoning_effort_models")
    }

    /// `config.custom_reasoning_model`: never send a system message or `temperature`.
    pub fn custom_reasoning_model(&self) -> bool {
        self.view.get_bool_or("config.custom_reasoning_model", false)
    }

    /// `config.add_user_to_requests`.
    pub fn add_user_to_requests(&self) -> bool {
        self.view.get_bool_or("config.add_user_to_requests", false)
    }

    /// `litellm.add_session_id_to_requests`.
    pub fn add_session_id_to_requests(&self) -> bool {
        self.view.get_bool_or("litellm.add_session_id_to_requests", false)
    }

    /// `litellm.custom_llm_provider`, an explicit provider override.
    pub fn custom_llm_provider(&self) -> Option<String> {
        self.text("litellm.custom_llm_provider")
    }

    /// `litellm.extra_body`, a JSON object merged into every request body.
    pub fn extra_body(&self) -> Option<serde_json::Value> {
        let raw = self.text("litellm.extra_body")?;
        let parsed = serde_json::from_str::<serde_json::Value>(&raw).ok()?;
        parsed.is_object().then_some(parsed)
    }

    /// The Claude thinking controls from `[config]`.
    pub fn claude_thinking(&self) -> ClaudeThinking {
        ClaudeThinking {
            extended: self.view.get_bool_or("config.enable_claude_extended_thinking", false),
            adaptive: self.view.get_bool_or("config.enable_claude_adaptive_thinking", false),
            budget_tokens: self
                .number("config.extended_thinking_budget_tokens")
                .and_then(|value| u32::try_from(value).ok())
                .unwrap_or(0),
            max_output_tokens: self
                .number("config.extended_thinking_max_output_tokens")
                .and_then(|value| u32::try_from(value).ok())
                .unwrap_or(0),
        }
    }

    /// `config.claude_extended_thinking_models_override`.
    pub fn claude_extended_thinking_models(&self) -> Vec<String> {
        self.view
            .get_string_list("config.claude_extended_thinking_models_override")
    }

    /// `config.claude_adaptive_thinking_models_override`.
    pub fn claude_adaptive_thinking_models(&self) -> Vec<String> {
        self.view
            .get_string_list("config.claude_adaptive_thinking_models_override")
    }

    /// OpenAI-compatible endpoint settings.
    pub fn openai(&self) -> OpenAiSettings {
        OpenAiSettings {
            key: self.text("openai.key").map(Secret::new),
            api_base: self.text("openai.api_base"),
            api_type: self.text("openai.api_type"),
            api_version: self.text("openai.api_version"),
            deployment_id: self.text("openai.deployment_id"),
            organization: self.text("openai.org"),
        }
    }

    /// Anthropic endpoint settings.
    pub fn anthropic(&self) -> AnthropicSettings {
        AnthropicSettings {
            key: self.text("anthropic.key").map(Secret::new),
            api_base: self.text("anthropic.api_base"),
            api_version: self.text("anthropic.api_version"),
        }
    }

    /// OpenRouter endpoint and routing settings.
    pub fn openrouter(&self) -> OpenRouterSettings {
        OpenRouterSettings {
            key: self.text("openrouter.key").map(Secret::new),
            api_base: self.text("openrouter.api_base"),
            provider_only: self.view.get_string_list("openrouter.provider_only"),
            provider_order: self.view.get_string_list("openrouter.provider_order"),
            allow_fallbacks: self.view.get_bool_or("openrouter.allow_fallbacks", true),
            reasoning_effort: self.text("openrouter.reasoning_effort"),
            reasoning_max_tokens: self
                .number("openrouter.reasoning_max_tokens")
                .and_then(|value| u32::try_from(value).ok())
                .unwrap_or(0),
            max_tokens: self
                .number("openrouter.max_tokens")
                .and_then(|value| u32::try_from(value).ok())
                .unwrap_or(0),
        }
    }

    /// AWS settings for Bedrock.
    pub fn aws(&self) -> AwsSettings {
        AwsSettings {
            access_key_id: self.text("aws.AWS_ACCESS_KEY_ID"),
            secret_access_key: self.text("aws.AWS_SECRET_ACCESS_KEY").map(Secret::new),
            session_token: self.text("aws.AWS_SESSION_TOKEN").map(Secret::new),
            region: self
                .text("aws.AWS_REGION_NAME")
                .or_else(|| self.text("aws.region"))
                .or_else(|| self.text("aws.AWS_REGION")),
        }
    }

    /// Google Cloud settings for Vertex.
    pub fn vertex(&self) -> VertexSettings {
        VertexSettings {
            project: self.text("vertexai.vertex_project"),
            location: self.text("vertexai.vertex_location"),
            credentials_path: self
                .text("google_application_credentials")
                .or_else(|| self.text("vertexai.credentials_path")),
            access_token: self
                .text("vertexai.access_token")
                .or_else(|| self.text("google_application_token"))
                .map(Secret::new),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use serde_json::json;

    use crate::testkit::JsonSettings;

    use super::*;

    fn settings(value: serde_json::Value) -> LlmSettings {
        LlmSettings::new(Arc::new(JsonSettings::new(value)))
    }

    #[test]
    fn model_is_required_and_trimmed() {
        assert!(settings(json!({})).model().is_err());
        assert_eq!(
            settings(json!({"config": {"model": " gpt-4o "}})).model().unwrap(),
            "gpt-4o"
        );
    }

    #[test]
    fn retries_are_clamped_and_invalid_values_fall_back() {
        assert_eq!(settings(json!({})).num_retries(), DEFAULT_NUM_RETRIES);
        assert_eq!(settings(json!({"config": {"num_retries": 2}})).num_retries(), 2);
        assert_eq!(
            settings(json!({"config": {"num_retries": 99}})).num_retries(),
            MAX_CONFIG_NUM_RETRIES
        );
        assert_eq!(
            settings(json!({"config": {"num_retries": -3}})).num_retries(),
            DEFAULT_NUM_RETRIES
        );
        assert_eq!(
            settings(json!({"config": {"num_retries": "x"}})).num_retries(),
            DEFAULT_NUM_RETRIES
        );
        assert_eq!(settings(json!({"config": {"num_retries": "7"}})).num_retries(), 7);
    }

    #[test]
    fn max_output_tokens_is_none_when_unset_and_floored_when_small() {
        assert_eq!(settings(json!({})).max_output_tokens(), None);
        assert_eq!(
            settings(json!({"config": {"max_output_tokens": 0}})).max_output_tokens(),
            None
        );
        assert_eq!(
            settings(json!({"config": {"max_output_tokens": 256}})).max_output_tokens(),
            Some(4096)
        );
        assert_eq!(
            settings(json!({"config": {"max_output_tokens": 8192}})).max_output_tokens(),
            Some(8192)
        );
    }

    #[test]
    fn credentials_are_masked_in_debug_output() {
        let openai = settings(json!({"openai": {"key": "sk-secret-value"}})).openai();
        assert_eq!(openai.key.as_ref().unwrap().expose(), "sk-secret-value");
        let rendered = format!("{openai:?}");
        assert!(!rendered.contains("sk-secret-value"));
        assert!(rendered.contains("redacted"));
    }

    #[test]
    fn aws_keys_are_read_case_insensitively() {
        let aws = settings(json!({"aws": {"aws_access_key_id": "AKIA", "aws_secret_access_key": "s3cr3t"}})).aws();
        assert_eq!(aws.access_key_id.as_deref(), Some("AKIA"));
        assert_eq!(aws.secret_access_key.as_ref().unwrap().expose(), "s3cr3t");
        assert!(!format!("{aws:?}").contains("s3cr3t"));
    }

    #[test]
    fn extra_body_accepts_json_text_only() {
        assert!(
            settings(json!({"litellm": {"extra_body": "{\"service_tier\": \"flex\"}"}}))
                .extra_body()
                .is_some()
        );
        assert!(
            settings(json!({"litellm": {"extra_body": "not json"}}))
                .extra_body()
                .is_none()
        );
    }

    #[test]
    fn ai_timeout_defaults_and_ignores_non_positive_values() {
        assert_eq!(
            settings(json!({})).ai_timeout(),
            Duration::from_secs(DEFAULT_AI_TIMEOUT_SECONDS)
        );
        assert_eq!(
            settings(json!({"config": {"ai_timeout": 5}})).ai_timeout(),
            Duration::from_secs(5)
        );
        assert_eq!(
            settings(json!({"config": {"ai_timeout": 0}})).ai_timeout(),
            Duration::from_secs(120)
        );
    }
}
