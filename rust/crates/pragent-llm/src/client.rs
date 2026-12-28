//! The object wave-2 commands hold: one [`AiHandler`] over every M1 backend.
//!
//! A call walks the model chain (`config.model`, then `config.fallback_models`). For each model
//! the policy shapes the request once, then the backend is retried on its own failures according
//! to [`Policy`]; when the model is out of attempts, the next model in the chain is tried and the
//! model that finally answered is what [`ChatResponse::model`] reports.

use std::sync::Arc;

use async_trait::async_trait;
use pragent_core::llm::{AiError, AiErrorKind, ChatRequest, ChatResponse};
use pragent_core::ports::SettingsView;
use pragent_core::ports::ai::{AiHandler, DeltaSink as CoreDeltaSink};

use crate::backend::{ProviderKind, Route, backend_for};
use crate::model::strip_provider_prefix;
use crate::policy::{AttemptFailure, Policy, hoist_system_into_user};
use crate::settings::LlmSettings;

/// The crate's client: one `reqwest::Client`, one policy, every backend.
#[derive(Debug)]
pub struct LlmClient {
    settings: LlmSettings,
    policy: Policy,
    http: reqwest::Client,
}

impl LlmClient {
    /// Build a client over a settings snapshot.
    ///
    /// The HTTP client is built once and reused by every backend, so a process has exactly one
    /// connection pool and one TLS stack.
    pub fn new(view: Arc<dyn SettingsView>) -> Result<Self, AiError> {
        Self::from_settings(LlmSettings::new(view))
    }

    /// Build a client over an already resolved settings snapshot.
    pub fn from_settings(settings: LlmSettings) -> Result<Self, AiError> {
        let policy = Policy::from_settings(&settings);
        Self::with_policy(settings, policy)
    }

    /// Build a client with an explicit policy, which is how tests shorten the retry delays.
    pub fn with_policy(settings: LlmSettings, policy: Policy) -> Result<Self, AiError> {
        let http = reqwest::Client::builder()
            .user_agent(concat!("pragent-llm/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|error| {
                AiError::new(
                    "settings",
                    AiErrorKind::Transport,
                    format!("HTTP client could not be built: {error}"),
                )
            })?;
        Ok(Self { settings, policy, http })
    }

    /// The settings snapshot.
    pub fn settings(&self) -> &LlmSettings {
        &self.settings
    }

    /// The policy in use.
    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    /// The model chain a call would walk.
    pub fn model_chain(&self) -> Result<Vec<String>, AiError> {
        Ok(self.policy.model_chain(&self.settings.model()?))
    }

    /// The route a model resolves to, for diagnostics and the `config` command.
    pub fn route_for(&self, model: &str) -> Result<Route, AiError> {
        Route::resolve(&self.settings, model)
    }

    /// Run one completion, streaming deltas when the request asks for streaming.
    pub async fn run<F>(&self, request: ChatRequest, mut sink: Option<&mut F>) -> Result<ChatResponse, AiError>
    where
        F: FnMut(&str) + Send,
    {
        let primary = if request.model.trim().is_empty() {
            self.settings.model()?
        } else {
            request.model.clone()
        };
        let chain = self.policy.model_chain(&primary);
        let mut failures: Vec<String> = Vec::new();
        let mut last_failure: Option<AttemptFailure> = None;

        for model in &chain {
            let attempt_sink = sink.as_deref_mut();
            match self.attempt_model(model, &request, attempt_sink).await {
                Ok(response) => return Ok(response),
                Err(failure) => {
                    failures.push(format!(
                        "{model}: {}: {}",
                        kind_name(failure.error.kind),
                        failure.error.message
                    ));
                    let fallback = self.policy.should_fallback(&failure);
                    last_failure = Some(failure);
                    if !fallback {
                        break;
                    }
                }
            }
        }

        let last = last_failure.unwrap_or_else(|| {
            AttemptFailure::new(AiError::new(
                "settings",
                AiErrorKind::Unsupported,
                "no model is configured",
            ))
        });
        if failures.len() > 1 {
            return Err(AiError {
                provider: last.error.provider.clone(),
                kind: last.error.kind,
                status: last.error.status,
                message: format!(
                    "every configured model failed for [{}]: {}",
                    chain.join(", "),
                    failures.join("; ")
                ),
            });
        }
        Err(last.error)
    }

    async fn attempt_model<F>(
        &self,
        model: &str,
        request: &ChatRequest,
        mut sink: Option<&mut F>,
    ) -> Result<ChatResponse, AttemptFailure>
    where
        F: FnMut(&str) + Send,
    {
        let route = Route::resolve(&self.settings, model).map_err(AttemptFailure::new)?;
        let backend = backend_for(&route, &self.settings, self.http.clone()).map_err(AttemptFailure::new)?;

        let mut shaped = request.clone();
        shaped.model = route.model.clone();
        shaped.stream = request.stream && backend.supports_streaming();
        self.policy
            .shape(&mut shaped, route.kind.as_str())
            .map_err(AttemptFailure::new)?;
        if self.policy.config().custom_reasoning_model
            && matches!(
                route.kind,
                ProviderKind::OpenAi | ProviderKind::Azure | ProviderKind::OpenRouter
            )
        {
            shaped.messages = hoist_system_into_user(shaped.messages);
        }
        let mut attempt: u32 = 1;
        let mut probe_retry_available = shaped.temperature.is_some();
        loop {
            let provider = backend.provider();
            let attempt_sink = sink
                .as_mut()
                .map(|callback| &mut **callback as &mut (dyn FnMut(&str) + Send));
            let result = backend.send(&shaped, attempt_sink).await;
            let failure = match result {
                Ok(response) => return Ok(response),
                Err(failure) => failure,
            };

            if probe_retry_available && self.policy.should_retry_without_temperature(&failure, true) {
                // The provider refuses `temperature`: remember it and replay once without it, the
                // way the Python handler retries a model whose metadata lied about support.
                tracing::debug!(
                    provider,
                    model = strip_provider_prefix(&shaped.model),
                    "provider rejected temperature; retrying without it"
                );
                self.policy.note_temperature_rejection(&shaped.model);
                shaped.temperature = None;
                probe_retry_available = false;
                continue;
            }
            probe_retry_available = probe_retry_available && shaped.temperature.is_some();

            let max_attempts = self.policy.max_attempts(&failure);
            if attempt < max_attempts {
                let delay = self.policy.retry_delay(&failure, attempt);
                tracing::debug!(
                    provider,
                    attempt,
                    max_attempts,
                    delay_ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
                    kind = kind_name(failure.error.kind),
                    "retrying the same model"
                );
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                attempt = attempt.saturating_add(1);
                continue;
            }
            return Err(failure);
        }
    }
}

#[async_trait]
impl AiHandler for LlmClient {
    fn name(&self) -> &'static str {
        "pragent-llm"
    }

    fn supports_streaming(&self) -> bool {
        true
    }

    async fn complete(&self, request: ChatRequest) -> Result<ChatResponse, AiError> {
        self.run::<fn(&str)>(request, None).await
    }

    async fn complete_streaming(
        &self,
        request: ChatRequest,
        mut on_delta: CoreDeltaSink<'_>,
    ) -> Result<ChatResponse, AiError> {
        let mut callback = |delta: &str| on_delta(delta);
        self.run(request, Some(&mut callback)).await
    }
}

/// The name used in the combined failure message, matching the Python exception class names.
fn kind_name(kind: AiErrorKind) -> &'static str {
    match kind {
        AiErrorKind::Auth => "AuthenticationError",
        AiErrorKind::RateLimited => "RateLimitError",
        AiErrorKind::Timeout => "TimeoutError",
        AiErrorKind::ContextWindowExceeded => "ContextWindowExceeded",
        AiErrorKind::ContentPolicy => "ContentPolicyError",
        AiErrorKind::BadRequest => "BadRequestError",
        AiErrorKind::Server => "ServerError",
        AiErrorKind::Transport => "ConnectionError",
        AiErrorKind::Malformed => "MalformedResponse",
        AiErrorKind::Unsupported => "UnsupportedError",
        AiErrorKind::Other => "ApiError",
    }
}

/// Re-export so a caller can name the delta callback type without importing the core trait module.
pub type StreamSink<'a> = CoreDeltaSink<'a>;
