# pragent-llm

Model backends, provider request shaping and the retry/fallback policy for the Rust PR-Agent.
Python counterpart: `pr_agent/algo/ai_handlers/*` plus
`pr_agent/algo/pr_processing.py::retry_with_fallback_models`.

```rust
let client = pragent_llm::LlmClient::new(settings_view)?;   // one reqwest::Client for the crate
let response = client.complete(request).await?;            // walks config.model + fallback_models
```

`LlmClient` implements `pragent_core::ports::AiHandler`, so a command holds `Arc<dyn AiHandler>`.

## Backends (M1, D3)

| Provider | Route | Notes |
|---|---|---|
| OpenAI | `openai/<model>` or a bare model id | `OPENAI.KEY`, optional `OPENAI.API_BASE` |
| Azure OpenAI | `azure/<model>`, or `OPENAI.API_TYPE=azure` | deployment path, `api-version`, `api-key` header |
| OpenRouter | `openrouter/<vendor>/<model>` | `HTTP-Referer`/`X-Title`, `[openrouter]` routing and reasoning, cost in `usage` |
| OpenAI-compatible | any base URL from `OPENAI.API_BASE` | accepts `vendor/model` ids unchanged |
| Anthropic | `anthropic/<model>` (or a bare `claude*` id with an Anthropic key) | Messages API, system hoisting, `max_tokens` required, cache control, thinking |
| Bedrock | `bedrock/<model-id-or-ARN>` | `--features bedrock`, Converse API, SigV4 |
| Vertex | `vertex_ai/<model>` | `--features vertex`, `generateContent` for Gemini, `rawPredict` for Claude |

A provider outside this list is `AiErrorKind::Unsupported` and never silently falls back (D3).

## `ChatRequest::params`

`params` is `serde_json::Value`; `src/params.rs` documents every key per backend. Summary:

- common: `context{command,pr_url}`, `user`, `session_id`, `reasoning_effort`, `seed`,
  `no_temperature`, `timeout_seconds`, `extra_headers`, `extra_body`;
- Azure: `azure.deployment_id`, `azure.api_version`;
- OpenRouter: `openrouter.provider`, `openrouter.transforms`, `openrouter.route` (`nitro`/`floor`),
  `openrouter.usage`, `openrouter.reasoning_max_tokens`;
- Anthropic: `anthropic.system`, `anthropic.thinking`, `anthropic.output_config`,
  `anthropic.cache_control`, `anthropic.beta`;
- Bedrock: `bedrock.region`, `bedrock.endpoint`, `bedrock.guardrail`, `bedrock.thinking`;
- Vertex: `vertex.project`, `vertex.location`, `vertex.access_token`, `vertex.endpoint`.

Unknown keys are ignored, so a caller written for one backend can pass extras all backends see.

## Policy

`src/policy.rs` applies, in one place and for every backend:

- same-model retries for retryable kinds only, `config.num_retries` (clamped to 10), honouring
  `Retry-After` up to 30 s or an exponential step with jitter; timeouts replay per
  `config.retry_same_model_on_timeout`, truncated empty answers per `retry_same_model_on_length`;
- the model chain `config.model` + `config.fallback_models`, with the model that answered recorded
  in `ChatResponse::model`; `config.fallback_models_on_model_not_found` (default true) decides
  whether a 404 falls through;
- sampling: `config.max_output_tokens` (raised to the 4096 floor), Claude extended/adaptive
  thinking, `config.reasoning_effort`, `config.seed`, `config.no_temperature_models` and the
  runtime "this model rejects temperature" probe;
- `config.add_user_to_requests` (`user` field) and `litellm.add_session_id_to_requests` (session id
  derived from the PR URL, same normalization as Python);
- usage from each provider's payload, and `cost_usd` only when the provider reports a price.

## Feature flags

```bash
cargo check -p pragent-llm --features bedrock,vertex   # both cloud backends
cargo test  -p pragent-llm                             # default build, no cloud deps
```

## Tests

`tests/*.rs` drive a real client against `wiremock`: success, streaming, same-model retry, retry
exhaustion, fallback, temperature probe-retry, each error classification, key redaction, and the
cloud backends with the host redirected through `bedrock.endpoint` / `vertex.endpoint`.

Not covered without credentials: a live SigV4 acceptance check, a live Google OAuth token
exchange, and provider rate-limit behaviour under real load.

## Known deviations from the Python handler

- No LiteLLM model registry: "does this model accept `temperature` / `reasoning_effort`" comes from
  the operator lists plus family rules, and a rejected `temperature` is learned at runtime.
- The built-in `CLAUDE_EXTENDED_THINKING_MODELS` registry is not ported; extended thinking applies to
  the configured override list, or to Claude ids when the feature is enabled.
- Bedrock has no streaming and no guardrail-blocked finish-reason check beyond the HTTP status;
  Vertex resolves a bearer token from settings rather than minting one from a service-account JSON
  (no RSA pin is owned by this crate).
