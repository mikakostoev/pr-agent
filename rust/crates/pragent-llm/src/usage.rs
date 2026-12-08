//! Token accounting and cost extraction.
//!
//! [`Usage`] is filled from what the provider reports. Cost is reported only when the provider
//! sends a price (`OpenRouter` returns one when the request asks for it); the crate keeps no price
//! table, so an unknown price stays `None` rather than becoming an invented number.

use pragent_core::llm::Usage;
use serde_json::Value;

/// Read an unsigned counter, accepting the string form some gateways return.
fn counter(value: Option<&Value>) -> u32 {
    match value {
        Some(Value::Number(number)) => number.as_u64().and_then(|value| u32::try_from(value).ok()).unwrap_or(0),
        Some(Value::String(text)) => text.trim().parse().unwrap_or(0),
        _ => 0,
    }
}

/// Read a floating-point amount, accepting the string form some gateways return.
fn amount(value: Option<&Value>) -> Option<f64> {
    match value {
        Some(Value::Number(number)) => number.as_f64().filter(|value| value.is_finite()),
        Some(Value::String(text)) => text.trim().parse::<f64>().ok().filter(|value| value.is_finite()),
        _ => None,
    }
}

/// The OpenAI-style `{"prompt_tokens", "completion_tokens", "total_tokens"}` block.
///
/// `total_tokens` is recomputed when the provider omits it, because callers log it.
pub fn from_openai(value: &Value) -> Usage {
    let usage = value.get("usage").filter(|usage| usage.is_object());
    let prompt = counter(usage.and_then(|usage| usage.get("prompt_tokens")))
        .max(counter(usage.and_then(|usage| usage.get("input_tokens"))));
    let completion = counter(usage.and_then(|usage| usage.get("completion_tokens")))
        .max(counter(usage.and_then(|usage| usage.get("output_tokens"))));
    let total = counter(usage.and_then(|usage| usage.get("total_tokens")));
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: if total > 0 {
            total
        } else {
            prompt.saturating_add(completion)
        },
    }
}

/// The Anthropic usage block, which splits cached tokens out of `input_tokens`.
///
/// LiteLLM reports `prompt_tokens = input_tokens + cache_creation_input_tokens +
/// cache_read_input_tokens`, and the Python handler logs that number, so the port does too.
pub fn from_anthropic(value: &Value) -> Usage {
    let usage = value.get("usage").filter(|usage| usage.is_object());
    let input = counter(usage.and_then(|usage| usage.get("input_tokens")));
    let cache_creation = counter(usage.and_then(|usage| usage.get("cache_creation_input_tokens")));
    let cache_read = counter(usage.and_then(|usage| usage.get("cache_read_input_tokens")));
    let completion = counter(usage.and_then(|usage| usage.get("output_tokens")));
    let prompt = input.saturating_add(cache_creation).saturating_add(cache_read);
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: prompt.saturating_add(completion),
    }
}

/// The Bedrock Converse usage block (`inputTokens`/`outputTokens`/`totalTokens`).
pub fn from_bedrock(value: &Value) -> Usage {
    let usage = value.get("usage");
    let prompt = counter(usage.and_then(|usage| usage.get("inputTokens")));
    let completion = counter(usage.and_then(|usage| usage.get("outputTokens")));
    let total = counter(usage.and_then(|usage| usage.get("totalTokens")));
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: if total > 0 {
            total
        } else {
            prompt.saturating_add(completion)
        },
    }
}

/// The Vertex `usageMetadata` block (`promptTokenCount`/`candidatesTokenCount`).
pub fn from_vertex(value: &Value) -> Usage {
    let usage = value.get("usageMetadata");
    let prompt = counter(usage.and_then(|usage| usage.get("promptTokenCount")));
    let completion = counter(usage.and_then(|usage| usage.get("candidatesTokenCount")));
    let total = counter(usage.and_then(|usage| usage.get("totalTokenCount")));
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: if total > 0 {
            total
        } else {
            prompt.saturating_add(completion)
        },
    }
}

/// A price the provider itself reported, in USD.
///
/// OpenRouter returns `usage.cost` for requests that opt into its cost-aware usage block; a
/// gateway may return `usage.total_cost`. Anything else is unknown and stays `None`.
pub fn cost_usd(value: &Value) -> Option<f64> {
    let usage = value.get("usage");
    amount(usage.and_then(|usage| usage.get("cost")))
        .or_else(|| amount(usage.and_then(|usage| usage.get("total_cost"))))
        .or_else(|| amount(usage.and_then(|usage| usage.get("cost_usd"))))
        .filter(|cost| *cost >= 0.0)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn openai_usage_recomputes_a_missing_total() {
        let usage = from_openai(&json!({"usage": {"prompt_tokens": 10, "completion_tokens": 5}}));
        assert_eq!(
            usage,
            Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15
            }
        );
    }

    #[test]
    fn anthropic_prompt_tokens_include_cached_prefixes() {
        let usage = from_anthropic(&json!({"usage": {
            "input_tokens": 10,
            "cache_creation_input_tokens": 100,
            "cache_read_input_tokens": 1000,
            "output_tokens": 7
        }}));
        assert_eq!(usage.prompt_tokens, 1110);
        assert_eq!(usage.total_tokens, 1117);
    }

    #[test]
    fn bedrock_and_vertex_usage_blocks_are_read() {
        let bedrock = from_bedrock(&json!({"usage": {"inputTokens": 3, "outputTokens": 4, "totalTokens": 7}}));
        assert_eq!(bedrock.total_tokens, 7);
        let vertex = from_vertex(&json!({"usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 4}}));
        assert_eq!(vertex.total_tokens, 7);
    }

    #[test]
    fn cost_is_none_when_the_provider_does_not_report_one() {
        assert_eq!(cost_usd(&json!({"usage": {"prompt_tokens": 1}})), None);
        assert_eq!(cost_usd(&json!({"usage": {"cost": 0.0012}})), Some(0.0012));
        assert_eq!(cost_usd(&json!({"usage": {"cost": "0.5"}})), Some(0.5));
        assert_eq!(cost_usd(&json!({"usage": {"cost": -1.0}})), None);
    }

    #[test]
    fn missing_usage_is_all_zero() {
        assert_eq!(from_openai(&json!({})), Usage::default());
    }
}
