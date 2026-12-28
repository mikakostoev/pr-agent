//! Backend selection, the one HTTP client type, and the shared HTTP helpers.
//!
//! A `ChatRequest` names a model and nothing else about the transport, so each attempt resolves a
//! [`Route`] from the settings snapshot: the backend family, the wire model id, the endpoint, the
//! credential and the deployment/region extras. Resolving per attempt (rather than once per
//! client) is what lets a fallback model belong to a different provider than the primary.
//!
//! Every backend speaks HTTP through the single [`reqwest::Client`] the client owns; there is no
//! second client type and no other TLS stack (`reqwest`'s `default-tls` is rustls in 0.13).

use std::fmt;
use std::time::Duration;

use pragent_core::llm::{AiError, AiErrorKind, ChatRequest, ChatResponse};
use reqwest::header::HeaderMap;

use crate::anthropic::AnthropicBackend;
use crate::error::{classify_status, classify_transport, redact};
use crate::model::split_provider;
use crate::openai::OpenAiBackend;
use crate::policy::AttemptFailure;
use crate::settings::{LlmSettings, Secret};

/// Default OpenAI endpoint (`OPENAI_DEFAULT_API_BASE` in the Python handler).
pub const OPENAI_DEFAULT_API_BASE: &str = "https://api.openai.com/v1";

/// Default OpenRouter endpoint.
pub const OPENROUTER_DEFAULT_API_BASE: &str = "https://openrouter.ai/api/v1";

/// Default Anthropic endpoint.
pub const ANTHROPIC_DEFAULT_API_BASE: &str = "https://api.anthropic.com";

/// Attribution headers OpenRouter asks for.
pub const OPENROUTER_SITE_URL: &str = "https://github.com/the-pr-agent/pr-agent";

/// Request title OpenRouter asks for.
pub const OPENROUTER_APP_TITLE: &str = "PR-Agent";

/// Receives streamed answer deltas.
pub type DeltaSink<'a> = &'a mut (dyn FnMut(&str) + Send);

/// The M1 backend families (D3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderKind {
    /// OpenAI and any OpenAI-compatible base URL.
    OpenAi,
    /// Azure OpenAI, which routes through a deployment path.
    Azure,
    /// OpenRouter, which adds attribution headers and provider routing.
    OpenRouter,
    /// The Anthropic Messages API.
    Anthropic,
    /// Amazon Bedrock over the Converse API.
    Bedrock,
    /// Google Vertex AI.
    Vertex,
}

impl ProviderKind {
    /// The provider identifier used in errors and logs.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Azure => "azure",
            Self::OpenRouter => "openrouter",
            Self::Anthropic => "anthropic",
            Self::Bedrock => "bedrock",
            Self::Vertex => "vertex",
        }
    }

    /// Parse a provider name from `litellm.custom_llm_provider`.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "openai" | "custom_openai" | "openai_like" => Some(Self::OpenAi),
            "azure" | "azure_ai" => Some(Self::Azure),
            "openrouter" => Some(Self::OpenRouter),
            "anthropic" => Some(Self::Anthropic),
            "bedrock" | "bedrock_mantle" | "converse" => Some(Self::Bedrock),
            "vertex_ai" | "vertex" => Some(Self::Vertex),
            _ => None,
        }
    }
}

/// Everything one attempt needs to reach its provider.
#[derive(Debug, Clone)]
pub struct Route {
    /// Backend family.
    pub kind: ProviderKind,
    /// Model id as configured.
    pub requested_model: String,
    /// Model id sent on the wire.
    pub model: String,
    /// Endpoint base URL.
    pub base_url: String,
    /// Credential, already resolved from settings.
    pub api_key: Option<Secret>,
    /// `api-version` query parameter, used by Azure.
    pub api_version: Option<String>,
    /// Azure deployment path segment.
    pub deployment: Option<String>,
    /// OpenAI organization header.
    pub organization: Option<String>,
    /// AWS region.
    pub region: Option<String>,
    /// Google Cloud project.
    pub project: Option<String>,
    /// Google Cloud location.
    pub location: Option<String>,
    /// AWS access key id (Bedrock).
    pub aws_access_key_id: Option<String>,
    /// AWS secret access key (Bedrock).
    pub aws_secret_access_key: Option<Secret>,
    /// AWS session token (Bedrock).
    pub aws_session_token: Option<Secret>,
}

impl Route {
    /// The secrets that must never appear in an error message.
    pub fn secrets(&self) -> Vec<&str> {
        [
            self.api_key.as_ref(),
            self.aws_secret_access_key.as_ref(),
            self.aws_session_token.as_ref(),
        ]
        .into_iter()
        .flatten()
        .map(Secret::expose)
        .collect()
    }

    /// Resolve the route for `model` from the settings snapshot.
    pub fn resolve(settings: &LlmSettings, model: &str) -> Result<Self, AiError> {
        let configured_provider = settings.custom_llm_provider();
        let (prefix, stripped) = split_provider(model);
        let kind = match (configured_provider.as_deref().and_then(ProviderKind::parse), prefix) {
            (Some(kind), _) => kind,
            (None, Some(prefix)) => ProviderKind::parse(prefix).ok_or_else(|| {
                AiError::new(
                    "settings",
                    AiErrorKind::Unsupported,
                    format!("model provider `{prefix}` is not supported by this build"),
                )
            })?,
            (None, None) => infer_kind(settings, stripped)?,
        };
        let mut route = Route {
            kind,
            requested_model: model.to_string(),
            model: stripped.to_string(),
            base_url: String::new(),
            api_key: None,
            api_version: None,
            deployment: None,
            organization: None,
            region: None,
            project: None,
            location: None,
            aws_access_key_id: None,
            aws_secret_access_key: None,
            aws_session_token: None,
        };
        route.fill(settings)?;
        Ok(route)
    }

    fn fill(&mut self, settings: &LlmSettings) -> Result<(), AiError> {
        match self.kind {
            ProviderKind::OpenAi => {
                let openai = settings.openai();
                self.base_url = openai.api_base.unwrap_or_else(|| OPENAI_DEFAULT_API_BASE.to_string());
                self.organization = openai.organization;
                self.api_key = match openai.key {
                    Some(key) if !key.is_empty() => Some(key),
                    _ if self.base_url != OPENAI_DEFAULT_API_BASE => None,
                    _ => {
                        return Err(AiError::new(
                            "openai",
                            AiErrorKind::Auth,
                            "openai.key is not set; supply OPENAI.KEY or set openai.api_base",
                        ));
                    }
                };
            }
            ProviderKind::Azure => {
                let openai = settings.openai();
                let base_url = openai.api_base.ok_or_else(|| {
                    AiError::new(
                        "azure",
                        AiErrorKind::Auth,
                        "openai.api_base is required for Azure OpenAI",
                    )
                })?;
                let api_version = openai.api_version.ok_or_else(|| {
                    AiError::new(
                        "azure",
                        AiErrorKind::Auth,
                        "openai.api_version is required for Azure OpenAI",
                    )
                })?;
                let deployment = match openai.deployment_id {
                    Some(deployment) if !deployment.is_empty() => Some(deployment),
                    _ => Some(self.model.clone()),
                };
                self.base_url = base_url;
                self.api_version = Some(api_version);
                self.deployment = deployment;
                self.organization = openai.organization;
                self.api_key = Some(openai.key.ok_or_else(|| {
                    AiError::new("azure", AiErrorKind::Auth, "openai.key is required for Azure OpenAI")
                })?);
            }
            ProviderKind::OpenRouter => {
                let openrouter = settings.openrouter();
                let openai = settings.openai();
                self.base_url = openrouter
                    .api_base
                    .or_else(|| openai.api_base.clone())
                    .unwrap_or_else(|| OPENROUTER_DEFAULT_API_BASE.to_string());
                self.api_key = openrouter.key.or(openai.key).filter(|key| !key.is_empty());
                if self.api_key.is_none() {
                    return Err(AiError::new(
                        "openrouter",
                        AiErrorKind::Auth,
                        "openrouter.key is not set; supply OPENROUTER.KEY",
                    ));
                }
            }
            ProviderKind::Anthropic => {
                let anthropic = settings.anthropic();
                self.base_url = anthropic
                    .api_base
                    .unwrap_or_else(|| ANTHROPIC_DEFAULT_API_BASE.to_string());
                self.api_version = Some(anthropic.api_version.unwrap_or_else(|| "2023-06-01".to_string()));
                self.api_key = Some(anthropic.key.filter(|key| !key.is_empty()).ok_or_else(|| {
                    AiError::new(
                        "anthropic",
                        AiErrorKind::Auth,
                        "anthropic.key is not set; supply ANTHROPIC.KEY",
                    )
                })?);
            }
            ProviderKind::Bedrock => {
                #[cfg(feature = "bedrock")]
                {
                    let aws = settings.aws();
                    self.region = aws.region.clone();
                    self.aws_access_key_id = aws.access_key_id;
                    self.aws_secret_access_key = aws.secret_access_key;
                    self.aws_session_token = aws.session_token;
                    let region = self.region.clone().ok_or_else(|| {
                        AiError::new(
                            "bedrock",
                            AiErrorKind::Auth,
                            "aws.AWS_REGION_NAME is not set; supply an AWS region",
                        )
                    })?;
                    if self.aws_access_key_id.is_none() || self.aws_secret_access_key.is_none() {
                        return Err(AiError::new(
                            "bedrock",
                            AiErrorKind::Auth,
                            "aws.AWS_ACCESS_KEY_ID and aws.AWS_SECRET_ACCESS_KEY are required for Bedrock",
                        ));
                    }
                    self.base_url = format!("https://bedrock-runtime.{region}.amazonaws.com");
                }
                #[cfg(not(feature = "bedrock"))]
                {
                    let _ = settings;
                    return Err(AiError::new(
                        "bedrock",
                        AiErrorKind::Unsupported,
                        "this build has no Bedrock support; rebuild with `--features bedrock`",
                    ));
                }
            }
            ProviderKind::Vertex => {
                #[cfg(feature = "vertex")]
                {
                    let vertex = settings.vertex();
                    self.project = vertex.project.clone();
                    self.location = vertex.location.clone();
                    self.api_key = vertex.access_token.clone();
                    let location = self.location.clone().ok_or_else(|| {
                        AiError::new(
                            "vertex",
                            AiErrorKind::Auth,
                            "vertexai.vertex_location is not set; supply a Google Cloud location",
                        )
                    })?;
                    if self.project.is_none() {
                        return Err(AiError::new(
                            "vertex",
                            AiErrorKind::Auth,
                            "vertexai.vertex_project is not set; supply a Google Cloud project",
                        ));
                    }
                    self.base_url = format!("https://{location}-aiplatform.googleapis.com");
                    if self.api_key.is_none() {
                        self.api_key = crate::vertex::resolve_access_token(&vertex)?;
                    }
                }
                #[cfg(not(feature = "vertex"))]
                {
                    let _ = settings;
                    return Err(AiError::new(
                        "vertex",
                        AiErrorKind::Unsupported,
                        "this build has no Vertex support; rebuild with `--features vertex`",
                    ));
                }
            }
        }
        Ok(())
    }
}

fn infer_kind(settings: &LlmSettings, model: &str) -> Result<ProviderKind, AiError> {
    let openai = settings.openai();
    // A `vendor/model` id without a known provider prefix is only meaningful against an explicit
    // OpenAI-compatible base URL (a gateway); otherwise it names a backend this build does not have.
    if let Some((prefix, _)) = model.split_once('/')
        && openai.api_base.is_none()
        && !prefix.is_empty()
    {
        return Err(AiError::new(
            "settings",
            AiErrorKind::Unsupported,
            format!("model provider `{prefix}` is not supported by this build, or set openai.api_base"),
        ));
    }
    let azure = openai
        .api_type
        .as_deref()
        .is_some_and(|kind| kind.eq_ignore_ascii_case("azure"));
    if azure
        || openai
            .api_base
            .as_deref()
            .is_some_and(|base| base.contains(".openai.azure.com"))
    {
        return Ok(ProviderKind::Azure);
    }
    let lower = model.to_ascii_lowercase();
    if lower.starts_with("anthropic.") || lower.contains("inference-profile") {
        return Ok(ProviderKind::Bedrock);
    }
    let openai_key = openai.key.as_ref().is_some_and(|key| !key.is_empty());
    if lower.contains("claude") && !openai_key && settings.anthropic().key.is_some() {
        return Ok(ProviderKind::Anthropic);
    }
    Ok(ProviderKind::OpenAi)
}

/// One provider backend: an immutable, pre-resolved request encoder.
#[async_trait::async_trait]
pub trait Backend: Send + Sync + fmt::Debug {
    /// Provider identifier used in errors and logs.
    fn provider(&self) -> &'static str;

    /// Whether [`Backend::send`] streams deltas to the sink as they arrive.
    fn supports_streaming(&self) -> bool {
        true
    }

    /// Perform one attempt.
    async fn send(&self, request: &ChatRequest, sink: Option<DeltaSink<'_>>) -> Result<ChatResponse, AttemptFailure>;
}

/// Build the backend for a resolved route.
///
/// The OpenRouter routing and reasoning controls live in `[openrouter]`, so the OpenRouter route
/// carries its endpoint settings along; the other families keep their extras in request params.
pub fn backend_for(
    route: &Route,
    settings: &LlmSettings,
    client: reqwest::Client,
) -> Result<Box<dyn Backend>, AiError> {
    match route.kind {
        ProviderKind::OpenAi | ProviderKind::Azure | ProviderKind::OpenRouter => Ok(Box::new(OpenAiBackend::new(
            route.clone(),
            settings.openrouter(),
            client,
        ))),
        ProviderKind::Anthropic => Ok(Box::new(AnthropicBackend::new(route.clone(), client))),
        ProviderKind::Bedrock => {
            #[cfg(feature = "bedrock")]
            {
                Ok(Box::new(crate::bedrock::BedrockBackend::new(route.clone(), client)))
            }
            #[cfg(not(feature = "bedrock"))]
            {
                let _ = client;
                Err(AiError::new(
                    "bedrock",
                    AiErrorKind::Unsupported,
                    "this build has no Bedrock support; rebuild with `--features bedrock`",
                ))
            }
        }
        ProviderKind::Vertex => {
            #[cfg(feature = "vertex")]
            {
                Ok(Box::new(crate::vertex::VertexBackend::new(route.clone(), client)))
            }
            #[cfg(not(feature = "vertex"))]
            {
                let _ = client;
                Err(AiError::new(
                    "vertex",
                    AiErrorKind::Unsupported,
                    "this build has no Vertex support; rebuild with `--features vertex`",
                ))
            }
        }
    }
}

/// Turn a failed response into a classified [`AttemptFailure`], keeping `Retry-After`.
pub(crate) async fn failure_from_response(
    provider: &str,
    response: reqwest::Response,
    secrets: &[&str],
) -> AttemptFailure {
    let status = response.status().as_u16();
    let retry_after = parse_retry_after(response.headers());
    let body = response.text().await.unwrap_or_default();
    let mut error = classify_status(provider, status, &body);
    error.message = redact(&error.message, secrets);
    AttemptFailure { error, retry_after }
}

/// Turn a transport failure into a classified [`AttemptFailure`].
pub(crate) fn failure_from_transport(provider: &str, error: &reqwest::Error) -> AttemptFailure {
    AttemptFailure::new(classify_transport(provider, error))
}

/// `Retry-After` in seconds, when it is finite and positive.
pub(crate) fn parse_retry_after(headers: &HeaderMap) -> Option<Duration> {
    let value = headers.get(reqwest::header::RETRY_AFTER)?.to_str().ok()?;
    let seconds = value.trim().parse::<f64>().ok()?;
    if !seconds.is_finite() || seconds <= 0.0 {
        return None;
    }
    Some(Duration::from_secs_f64(seconds))
}

/// Join a base URL and a path without doubling or dropping the separator.
pub(crate) fn join_url(base: &str, path: &str) -> String {
    format!("{}/{}", base.trim_end_matches('/'), path.trim_start_matches('/'))
}

/// Apply the caller's extra headers to a request builder.
pub(crate) fn with_extra_headers(
    mut builder: reqwest::RequestBuilder,
    request: &ChatRequest,
) -> reqwest::RequestBuilder {
    for (name, value) in crate::params::RequestParams::new(&request.params).extra_headers() {
        builder = builder.header(name, value);
    }
    builder
}

/// Send one HTTP request with the policy's timeout.
///
/// A transport failure is classified here; a non-success status is returned to the backend, which
/// knows the credential to redact out of the provider's message.
pub(crate) async fn execute(
    provider: &str,
    builder: reqwest::RequestBuilder,
    timeout: Duration,
) -> Result<reqwest::Response, AttemptFailure> {
    builder
        .timeout(timeout)
        .send()
        .await
        .map_err(|error| failure_from_transport(provider, &error))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;

    use crate::testkit::JsonSettings;

    use super::*;

    fn settings(value: serde_json::Value) -> LlmSettings {
        LlmSettings::new(Arc::new(JsonSettings::new(value)))
    }

    #[test]
    fn prefixed_models_select_their_backend() {
        let settings = settings(json!({
            "openai": {"key": "sk-openai"},
            "anthropic": {"key": "sk-anthropic"},
            "openrouter": {"key": "sk-router"},
            "aws": {"AWS_ACCESS_KEY_ID": "AKIA", "AWS_SECRET_ACCESS_KEY": "s", "AWS_REGION_NAME": "us-east-1"}
        }));
        assert_eq!(
            Route::resolve(&settings, "openai/gpt-4o-mini").unwrap().kind,
            ProviderKind::OpenAi
        );
        assert_eq!(
            Route::resolve(&settings, "anthropic/claude-sonnet-4-6").unwrap().kind,
            ProviderKind::Anthropic
        );
        assert_eq!(
            Route::resolve(&settings, "openrouter/z-ai/glm-5").unwrap().kind,
            ProviderKind::OpenRouter
        );
        assert_eq!(
            Route::resolve(&settings, "openrouter/z-ai/glm-5").unwrap().model,
            "z-ai/glm-5"
        );
    }

    #[test]
    fn an_unknown_provider_prefix_is_unsupported() {
        let route = Route::resolve(&settings(json!({"openai": {"key": "k"}})), "cohere/command-r");
        let error = route.unwrap_err();
        assert_eq!(error.kind, AiErrorKind::Unsupported);
        assert!(error.message.contains("cohere"));
        // The same id is accepted when an OpenAI-compatible gateway is configured explicitly.
        let gateway = settings(json!({"openai": {"api_base": "http://127.0.0.1:8080/v1"}}));
        let route = Route::resolve(&gateway, "cohere/command-r").unwrap();
        assert_eq!(route.kind, ProviderKind::OpenAi);
        assert_eq!(route.model, "cohere/command-r");
    }

    #[test]
    fn a_bare_model_uses_the_openai_endpoint() {
        let route = Route::resolve(&settings(json!({"openai": {"key": "sk-1"}})), "gpt-4o-mini").unwrap();
        assert_eq!(route.kind, ProviderKind::OpenAi);
        assert_eq!(route.base_url, OPENAI_DEFAULT_API_BASE);
    }

    #[test]
    fn openai_without_a_key_is_an_auth_error() {
        let error = Route::resolve(&settings(json!({})), "gpt-4o-mini").unwrap_err();
        assert_eq!(error.kind, AiErrorKind::Auth);
        // A self-hosted compatible endpoint needs no key.
        let route = Route::resolve(
            &settings(json!({"openai": {"api_base": "http://127.0.0.1:8080/v1"}})),
            "local",
        )
        .unwrap();
        assert!(route.api_key.is_none());
    }

    #[test]
    fn azure_requires_api_version_and_a_deployment() {
        let azure = settings(json!({"openai": {
            "key": "k", "api_type": "azure", "api_base": "https://x.openai.azure.com",
            "api_version": "2024-02-01", "deployment_id": "dep"
        }}));
        let route = Route::resolve(&azure, "gpt-4o-mini").unwrap();
        assert_eq!(route.kind, ProviderKind::Azure);
        assert_eq!(route.deployment.as_deref(), Some("dep"));
        assert_eq!(route.api_version.as_deref(), Some("2024-02-01"));

        let missing =
            settings(json!({"openai": {"key": "k", "api_type": "azure", "api_base": "https://x.openai.azure.com"}}));
        assert_eq!(
            Route::resolve(&missing, "gpt-4o-mini").unwrap_err().kind,
            AiErrorKind::Auth
        );
    }

    #[test]
    fn unknown_prefix_from_the_custom_provider_setting_is_reported() {
        let sett = settings(json!({
            "openai": {"key": "k"},
            "anthropic": {"key": "sk-ant"},
            "litellm": {"custom_llm_provider": "anthropic"}
        }));
        let route = Route::resolve(&sett, "claude-sonnet-4-6").unwrap();
        assert_eq!(route.kind, ProviderKind::Anthropic);
    }

    #[test]
    fn bedrock_route_is_feature_gated() {
        let sett = settings(json!({"aws": {
            "AWS_ACCESS_KEY_ID": "a", "AWS_SECRET_ACCESS_KEY": "b", "AWS_REGION_NAME": "us-east-1"
        }}));
        let resolved = Route::resolve(&sett, "bedrock/anthropic.claude-sonnet-4-6");
        #[cfg(feature = "bedrock")]
        {
            let route = resolved.unwrap();
            assert_eq!(route.kind, ProviderKind::Bedrock);
            assert_eq!(route.base_url, "https://bedrock-runtime.us-east-1.amazonaws.com");
            assert!(route.secrets().contains(&"b"));
        }
        #[cfg(not(feature = "bedrock"))]
        {
            let error = resolved.unwrap_err();
            assert_eq!(error.kind, AiErrorKind::Unsupported);
            assert!(error.message.contains("--features bedrock"));
        }
    }

    #[test]
    fn retry_after_is_parsed_only_when_usable() {
        let mut headers = HeaderMap::new();
        headers.insert(reqwest::header::RETRY_AFTER, "3".parse().unwrap());
        assert_eq!(parse_retry_after(&headers), Some(Duration::from_secs(3)));
        headers.insert(reqwest::header::RETRY_AFTER, "-1".parse().unwrap());
        assert_eq!(parse_retry_after(&headers), None);
        headers.insert(reqwest::header::RETRY_AFTER, "soon".parse().unwrap());
        assert_eq!(parse_retry_after(&headers), None);
        assert_eq!(parse_retry_after(&HeaderMap::new()), None);
    }

    #[test]
    fn urls_join_without_doubling_separators() {
        assert_eq!(join_url("https://x/v1/", "/chat"), "https://x/v1/chat");
        assert_eq!(join_url("https://x/v1", "chat"), "https://x/v1/chat");
    }
}
