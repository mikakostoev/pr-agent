//! Model-name facts the Python handler gets from LiteLLM's bundled model metadata.
//!
//! The port has no equivalent registry, so it uses two sources instead: the operator's explicit
//! lists (`config.no_temperature_models`, `config.additional_reasoning_effort_models` and the
//! Claude thinking overrides) and the family rules below. Anything a family rule cannot decide is
//! discovered at runtime: a provider that rejects `temperature` makes the policy retry once
//! without it and remembers the model.

use std::sync::LazyLock;

use regex::Regex;

/// Provider prefixes a configured model id may carry, mirroring LiteLLM's `provider/model` form.
const PROVIDER_PREFIXES: &[&str] = &[
    "openai/",
    "azure/",
    "azure_ai/",
    "anthropic/",
    "bedrock/",
    "converse/",
    "vertex_ai/",
    "openrouter/",
    "text-completion-openai/",
];

/// Strip the provider prefixes a model id can carry.
pub fn strip_provider_prefix(model: &str) -> &str {
    let mut current = model.trim();
    loop {
        match PROVIDER_PREFIXES.iter().find_map(|prefix| current.strip_prefix(prefix)) {
            Some(stripped) => current = stripped,
            None => return current,
        }
    }
}

/// Whether the model is in one of the known reasoning families.
///
/// Mirrors the ids LiteLLM's metadata marks reasoning-capable closely enough that a configured
/// `config.reasoning_effort` reaches the same models; `config.additional_reasoning_effort_models`
/// covers every other endpoint.
pub fn is_reasoning_model(model: &str) -> bool {
    let base = strip_provider_prefix(model).to_ascii_lowercase();
    let base = base.rsplit(':').next().unwrap_or(&base).to_string();
    if base.starts_with("o1") || base.starts_with("o3") || base.starts_with("o4") {
        return true;
    }
    if base.starts_with("gpt-5") || base.starts_with("gpt-6") {
        return true;
    }
    if base.starts_with("grok-3") || base.starts_with("grok-4") {
        return true;
    }
    base.contains("thinking")
}

/// Whether the model is a Claude model, including opaque Bedrock inference-profile ARNs.
pub fn is_claude_model(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.contains("claude") || lower.contains("anthropic.")
}

/// Whether the model requires the adaptive-thinking API rather than a token budget.
///
/// The pattern is the one `_is_claude_adaptive_thinking_model` uses: Opus 4.7/4.8,
/// Opus/Sonnet/Fable 5.x and Haiku 5.5.
pub fn is_adaptive_claude_model(model: &str) -> bool {
    static ADAPTIVE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(r"claude-(?:opus-4-(?:7|8)|(?:opus|sonnet|fable)-5|haiku-5-5)(?:[^0-9]|$)").ok());
    let normalized = model.to_ascii_lowercase().replace(['_', '.'], "-");
    ADAPTIVE.as_ref().is_some_and(|pattern| pattern.is_match(&normalized))
}

/// The completion-limit parameter a model expects.
///
/// OpenAI's GPT-6 family wants `max_completion_tokens`; every other compatible endpoint on this
/// route keeps the older `max_tokens` name, as `_output_token_limit_param` decides.
pub fn output_token_param(model: &str) -> &'static str {
    let base = strip_provider_prefix(model).to_ascii_lowercase();
    if base.starts_with("gpt-6") {
        "max_completion_tokens"
    } else {
        "max_tokens"
    }
}

/// `provider/model` split into the provider prefix and the wire model id.
pub fn split_provider(model: &str) -> (Option<&str>, &str) {
    let trimmed = model.trim();
    match trimmed.split_once('/') {
        Some((prefix, rest)) if PROVIDER_PREFIXES.iter().any(|known| *known == format!("{prefix}/")) => {
            (Some(prefix), rest)
        }
        _ => (None, trimmed),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn stacked_prefixes_are_stripped() {
        assert_eq!(strip_provider_prefix("azure/openai/gpt-5.1"), "gpt-5.1");
        assert_eq!(
            strip_provider_prefix("openrouter/anthropic/claude-sonnet-4-6"),
            "claude-sonnet-4-6"
        );
        assert_eq!(strip_provider_prefix("gpt-4o-mini"), "gpt-4o-mini");
    }

    #[test]
    fn reasoning_families_are_recognized() {
        for model in [
            "o3-mini",
            "gpt-5.1-codex",
            "openai/gpt-6.1-sol",
            "grok-4.5",
            "gemini-3-pro-thinking",
        ] {
            assert!(is_reasoning_model(model), "{model}");
        }
        for model in ["gpt-4o-mini", "claude-sonnet-4-6", "deepseek-chat"] {
            assert!(!is_reasoning_model(model), "{model}");
        }
    }

    #[test]
    fn adaptive_claude_detection_matches_the_python_pattern() {
        assert!(is_adaptive_claude_model("claude-opus-4-7"));
        assert!(is_adaptive_claude_model("anthropic.claude-sonnet-5-0"));
        assert!(is_adaptive_claude_model("us.anthropic.claude-haiku-5-5-v1:0"));
        assert!(is_adaptive_claude_model("claude-opus-4.8"));
        assert!(!is_adaptive_claude_model("claude-sonnet-4-6"));
        assert!(!is_adaptive_claude_model("claude-opus-4-6"));
    }

    #[test]
    fn output_token_parameter_follows_the_model_family() {
        assert_eq!(output_token_param("gpt-6.1-sol"), "max_completion_tokens");
        assert_eq!(output_token_param("openai/gpt-6-luna"), "max_completion_tokens");
        assert_eq!(output_token_param("gpt-4o-mini"), "max_tokens");
    }

    #[test]
    fn provider_split_only_matches_known_prefixes() {
        assert_eq!(
            split_provider("openrouter/z-ai/glm-5"),
            (Some("openrouter"), "z-ai/glm-5")
        );
        assert_eq!(split_provider("gpt-4o-mini"), (None, "gpt-4o-mini"));
        assert_eq!(split_provider("some/unknown-model"), (None, "some/unknown-model"));
    }
}
