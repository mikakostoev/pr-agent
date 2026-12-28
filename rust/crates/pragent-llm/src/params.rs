//! The `ChatRequest::params` contract shared by every backend.
//!
//! `pragent_core::llm::ChatRequest` carries a single `params: serde_json::Value` instead of a
//! per-provider struct, because Python passes the same extras through `**kwargs` into LiteLLM.
//! This module is the one place that reads those keys, and the table below is the published
//! `llm-request` decision: wave-2 commands and the `config` command write exactly these names.
//!
//! # Common keys (any backend)
//!
//! | Key | Type | Meaning |
//! |---|---|---|
//! | `context` | object | `{"command": str, "pr_url": str}`; derives the `user` field and session id |
//! | `user` | string | OpenAI `user` field; overrides the value derived from `context` |
//! | `session_id` | string | provider session identifier; overrides the value derived from `context` |
//! | `reasoning_effort` | string | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` |
//! | `seed` | integer | fixed sampling seed |
//! | `no_temperature` | bool | drop `temperature` for this call regardless of the model list |
//! | `timeout_seconds` | integer | per-call request timeout override |
//! | `extra_headers` | object | additional request headers; secrets are never logged |
//! | `extra_body` | object | merged into the request body last, like `litellm.extra_body` |
//!
//! # OpenAI-compatible (`openai`, `azure`, `openrouter`, compatible base URLs)
//!
//! | Key | Type | Meaning |
//! |---|---|---|
//! | `azure.deployment_id` | string | deployment path segment for this call |
//! | `azure.api_version` | string | `api-version` query parameter for this call |
//! | `openrouter.provider` | object | `{"only": [...], "order": [...], "allow_fallbacks": bool}` |
//! | `openrouter.transforms` | array | OpenRouter `transforms` (for example `["middle-out"]`) |
//! | `openrouter.route` | string | `nitro` or `floor`, appended to the model id |
//! | `openrouter.usage` | bool | request OpenRouter's cost-inclusive `usage` block (default true) |
//!
//! # Anthropic
//!
//! | Key | Type | Meaning |
//! |---|---|---|
//! | `anthropic.system` | string or array | hoisted system prompt; overrides `Role::System` messages |
//! | `anthropic.thinking` | object | `{"type": "enabled", "budget_tokens": n}` or `{"type": "adaptive"}` |
//! | `anthropic.output_config` | object | `{"effort": "..."}`, sent with adaptive thinking |
//! | `anthropic.cache_control` | array | injection points `[{"location": "system"\|"message", "role": str, "index": n}]` |
//! | `anthropic.beta` | array | `anthropic-beta` header values |
//! | `anthropic.temperature` | number | overrides `ChatRequest::temperature` |
//!
//! # Bedrock (`bedrock` feature)
//!
//! | Key | Type | Meaning |
//! |---|---|---|
//! | `bedrock.region` | string | overrides `aws.AWS_REGION_NAME` |
//! | `bedrock.endpoint` | string | overrides the runtime host, for a VPC interface endpoint |
//! | `bedrock.guardrail` | object | `{"identifier": str, "version": str, "trace": str}` |
//! | `bedrock.thinking` | object | same shape as the Anthropic thinking object |
//!
//! # Vertex (`vertex` feature)
//!
//! | Key | Type | Meaning |
//! |---|---|---|
//! | `vertex.project` | string | overrides `vertexai.vertex_project` |
//! | `vertex.location` | string | overrides `vertexai.vertex_location` |
//! | `vertex.access_token` | string | overrides the bearer token resolved from settings |
//! | `vertex.endpoint` | string | overrides the regional host (emulator or private endpoint) |
//!
//! Unknown keys are ignored rather than rejected, so a caller written for one backend can pass
//! extras that only the selected backend understands.

use serde_json::Value;

/// One Anthropic prompt-cache injection point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachePoint {
    /// `system` or `message`.
    pub location: String,
    /// Message role the point applies to, when `location` is `message`.
    pub role: Option<String>,
    /// Zero-based message index, when `location` is `message`.
    pub index: Option<usize>,
}

/// Read-only accessor over one `ChatRequest::params` value.
#[derive(Debug, Clone, Copy)]
pub struct RequestParams<'a> {
    value: &'a Value,
}

impl<'a> RequestParams<'a> {
    /// Wrap a params value. `Value::Null` is treated as an empty object.
    pub fn new(value: &'a Value) -> Self {
        Self { value }
    }

    /// The raw value at a dotted path (`anthropic.thinking`, `context.pr_url`).
    pub fn get(&self, path: &str) -> Option<&'a Value> {
        let mut current = self.value;
        for segment in path.split('.') {
            current = current.get(segment)?;
        }
        if current.is_null() { None } else { Some(current) }
    }

    /// A string at a dotted path.
    pub fn str(&self, path: &str) -> Option<&'a str> {
        self.get(path)?
            .as_str()
            .map(str::trim)
            .filter(|value| !value.is_empty())
    }

    /// A boolean at a dotted path, accepting the string forms a TOML or env override can carry.
    pub fn bool(&self, path: &str) -> Option<bool> {
        match self.get(path)? {
            Value::Bool(value) => Some(*value),
            Value::String(value) => match value.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" | "on" => Some(true),
                "false" | "0" | "no" | "off" => Some(false),
                _ => None,
            },
            Value::Number(number) => number.as_i64().map(|value| value != 0),
            _ => None,
        }
    }

    /// An unsigned integer at a dotted path.
    pub fn u32(&self, path: &str) -> Option<u32> {
        match self.get(path)? {
            Value::Number(number) => number.as_u64().and_then(|value| u32::try_from(value).ok()),
            Value::String(value) => value.trim().parse().ok(),
            _ => None,
        }
    }

    /// A signed integer at a dotted path.
    pub fn i64(&self, path: &str) -> Option<i64> {
        match self.get(path)? {
            Value::Number(number) => number.as_i64(),
            Value::String(value) => value.trim().parse().ok(),
            _ => None,
        }
    }

    /// A string list at a dotted path, accepting a comma-separated override.
    pub fn strings(&self, path: &str) -> Vec<String> {
        match self.get(path) {
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .map(ToOwned::to_owned)
                .collect(),
            Some(Value::String(value)) => value
                .split(',')
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .map(ToOwned::to_owned)
                .collect(),
            _ => Vec::new(),
        }
    }

    /// The command the caller is running, from `context.command`.
    pub fn command(&self) -> Option<&'a str> {
        self.str("context.command")
    }

    /// The pull-request URL, from `context.pr_url`.
    pub fn pr_url(&self) -> Option<&'a str> {
        self.str("context.pr_url")
    }

    /// Whether the caller asked to drop `temperature` for this call.
    pub fn no_temperature(&self) -> bool {
        self.bool("no_temperature").unwrap_or(false)
    }

    /// Extra request headers, in insertion order when the object is a JSON map.
    pub fn extra_headers(&self) -> Vec<(String, String)> {
        let mut headers = Vec::new();
        if let Some(Value::Object(map)) = self.get("extra_headers") {
            for (name, value) in map {
                if let Some(value) = value.as_str() {
                    headers.push((name.clone(), value.to_string()));
                }
            }
        }
        headers
    }

    /// The Anthropic thinking configuration, when the caller set one.
    pub fn thinking(&self, backend: &str) -> Option<&'a Value> {
        self.get(&format!("{backend}.thinking"))
            .filter(|value| value.is_object())
    }

    /// The Anthropic prompt-cache injection points.
    pub fn cache_points(&self) -> Vec<CachePoint> {
        let Some(Value::Array(points)) = self.get("anthropic.cache_control") else {
            return Vec::new();
        };
        points
            .iter()
            .filter_map(|point| {
                let location = point
                    .get("location")
                    .and_then(Value::as_str)?
                    .trim()
                    .to_ascii_lowercase();
                Some(CachePoint {
                    location,
                    role: point.get("role").and_then(Value::as_str).map(str::to_string),
                    index: point
                        .get("index")
                        .and_then(Value::as_u64)
                        .and_then(|index| usize::try_from(index).ok()),
                })
            })
            .collect()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use serde_json::json;

    use super::*;

    fn params() -> Value {
        json!({
            "context": {"command": "review", "pr_url": "https://github.com/o/r/pull/7"},
            "reasoning_effort": "high",
            "no_temperature": "true",
            "seed": "42",
            "extra_headers": {"X-Test": "1"},
            "anthropic": {
                "thinking": {"type": "enabled", "budget_tokens": 2048},
                "cache_control": [{"location": "system"}, {"location": "message", "role": "user", "index": 0}]
            },
            "openrouter": {"provider": {"only": ["z-ai"]}, "route": "nitro"}
        })
    }

    #[test]
    fn dotted_lookup_reads_nested_keys() {
        let value = params();
        let params = RequestParams::new(&value);
        assert_eq!(params.command(), Some("review"));
        assert_eq!(params.pr_url(), Some("https://github.com/o/r/pull/7"));
        assert_eq!(params.get("openrouter.provider.only").unwrap(), &json!(["z-ai"]));
        assert!(params.get("missing.key").is_none());
    }

    #[test]
    fn scalars_accept_string_overrides() {
        let value = params();
        let params = RequestParams::new(&value);
        assert_eq!(params.bool("no_temperature"), Some(true));
        assert_eq!(params.i64("seed"), Some(42));
        assert_eq!(params.str("reasoning_effort"), Some("high"));
    }

    #[test]
    fn cache_points_are_typed() {
        let value = params();
        let points = RequestParams::new(&value).cache_points();
        assert_eq!(points.len(), 2);
        assert_eq!(points[0].location, "system");
        assert_eq!(points[1].role.as_deref(), Some("user"));
        assert_eq!(points[1].index, Some(0));
    }

    #[test]
    fn thinking_is_looked_up_per_backend() {
        let value = params();
        let params = RequestParams::new(&value);
        assert!(params.thinking("anthropic").is_some());
        assert!(params.thinking("bedrock").is_none());
    }

    #[test]
    fn null_params_behave_like_an_empty_object() {
        let params = RequestParams::new(&Value::Null);
        assert!(params.command().is_none());
        assert!(params.cache_points().is_empty());
        assert!(params.extra_headers().is_empty());
    }
}
