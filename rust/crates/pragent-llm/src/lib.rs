//! Model backends, provider request shaping and the retry/fallback policy.
//!
//! Python reaches every provider through LiteLLM (`pr_agent/algo/ai_handlers/litellm_ai_handler.py`
//! plus `algo/pr_processing.py::retry_with_fallback_models`). The port keeps the behaviour and
//! drops the SDK: one [`reqwest::Client`], one backend per family, and one [`Policy`] that decides
//! retries, fallbacks and sampling.
//!
//! M1 backends (D3): OpenAI-compatible (OpenAI, Azure OpenAI, OpenRouter, any `OPENAI.API_BASE`),
//! Anthropic, Bedrock and Vertex. A configured provider outside that list fails with
//! [`AiErrorKind::Unsupported`](pragent_core::llm::AiErrorKind::Unsupported) rather than silently
//! falling back.
//!
//! ```no_run
//! use std::sync::Arc;
//!
//! use pragent_core::llm::ChatRequest;
//! use pragent_core::ports::SettingsView;
//! use pragent_core::ports::ai::AiHandler;
//! use pragent_llm::LlmClient;
//!
//! async fn ask(settings: Arc<dyn SettingsView>, request: ChatRequest) -> Result<String, pragent_core::llm::AiError> {
//!     let client = LlmClient::new(settings)?;
//!     let response = client.complete(request).await?;
//!     Ok(response.content)
//! }
//! ```
//!
//! # Feature flags
//!
//! `bedrock` and `vertex` are opt-in so the default build carries no SigV4/OAuth code:
//!
//! ```text
//! cargo check -p pragent-llm --features bedrock,vertex
//! ```
//!
//! # Credentials
//!
//! Every credential comes from the settings view (`OPENAI.KEY`, `ANTHROPIC.KEY`, `AWS.*`,
//! `GOOGLE_APPLICATION_CREDENTIALS`), is wrapped in [`Secret`] so `Debug` output cannot print it,
//! and is stripped out of any provider message that reaches an error.

#![cfg_attr(test, allow(clippy::unwrap_used))]

pub mod anthropic;
pub mod backend;
pub mod client;
pub mod error;
pub mod model;
pub mod openai;
pub mod params;
pub mod policy;
pub mod settings;
pub mod sse;
pub mod testkit;
pub mod usage;

#[cfg(feature = "bedrock")]
pub mod bedrock;
#[cfg(feature = "vertex")]
pub mod vertex;

pub use anthropic::AnthropicBackend;
pub use backend::{Backend, DeltaSink, ProviderKind, Route, backend_for};
pub use client::LlmClient;
pub use error::{classify_status, redact};
pub use model::{is_claude_model, is_reasoning_model, strip_provider_prefix};
pub use openai::OpenAiBackend;
pub use params::RequestParams;
pub use policy::{AttemptFailure, Policy, PolicyConfig, ReasoningEffort};
pub use settings::{LlmSettings, Secret};
