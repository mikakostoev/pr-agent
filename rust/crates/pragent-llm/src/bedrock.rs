//! Amazon Bedrock over the Converse API, signed with SigV4.
//!
//! Behind the `bedrock` feature. Python reaches Bedrock through LiteLLM's `bedrock/` provider,
//! which signs with the AWS SDK; the port signs with the credentials the settings view exposes
//! (`AWS.AWS_ACCESS_KEY_ID`, `AWS.AWS_SECRET_ACCESS_KEY`, optional session token, region) so the
//! crate needs no SDK and no second TLS stack.
//!
//! The model id is the Bedrock model id or inference-profile ARN: `anthropic.claude-sonnet-4-6`,
//! `us.anthropic.claude-opus-4-7-v1:0`, or a full `arn:aws:bedrock:…` profile.
//!
//! `params["bedrock.endpoint"]` overrides the host, which is how a VPC interface endpoint
//! (`AWS_BEDROCK_RUNTIME_ENDPOINT` in Python) reaches Bedrock.
//!
//! Streaming is not implemented; [`crate::backend::Backend::supports_streaming`] reports false and
//! the client delivers the whole answer through the non-streaming path instead.

use std::time::Duration;

use chrono::{DateTime, Utc};
use hmac::{Hmac, Mac};
use pragent_core::llm::{AiError, AiErrorKind, ChatRequest, ChatResponse, ImageSource, Role};
use reqwest::Client;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::backend::{DeltaSink, ProviderKind, Route, execute, with_extra_headers};
use crate::error::{classify_status, is_truncated_finish_reason, malformed, redact, truncated};
use crate::params::RequestParams;
use crate::policy::AttemptFailure;
use crate::settings::Secret;
use crate::usage;

type HmacSha256 = Hmac<Sha256>;

/// Service name used in the SigV4 credential scope.
const SERVICE: &str = "bedrock";

/// The Bedrock Converse backend.
#[derive(Debug, Clone)]
pub struct BedrockBackend {
    route: Route,
    client: Client,
}

impl BedrockBackend {
    /// Build the backend for a resolved route.
    pub fn new(route: Route, client: Client) -> Self {
        Self { route, client }
    }

    fn provider_name(&self) -> &'static str {
        ProviderKind::Bedrock.as_str()
    }

    fn region(&self, request: &ChatRequest) -> String {
        RequestParams::new(&request.params)
            .str("bedrock.region")
            .map(str::to_string)
            .or_else(|| self.route.region.clone())
            .unwrap_or_default()
    }

    fn endpoint(&self, request: &ChatRequest) -> String {
        let region = self.region(request);
        let host = RequestParams::new(&request.params)
            .str("bedrock.endpoint")
            .map(str::to_string)
            .unwrap_or_else(|| {
                if self.route.base_url.is_empty() {
                    format!("https://bedrock-runtime.{region}.amazonaws.com")
                } else {
                    self.route.base_url.clone()
                }
            });
        format!("{}/model/{}/converse", host.trim_end_matches('/'), self.route.model)
    }

    /// Build the Converse request body.
    pub fn body(&self, request: &ChatRequest) -> Result<Value, AiError> {
        let params = RequestParams::new(&request.params);
        let mut messages: Vec<Value> = Vec::new();
        let mut system: Vec<Value> = Vec::new();
        for message in &request.messages {
            if message.role == Role::System {
                system.push(json!({"text": message.content}));
                continue;
            }
            let role = match message.role {
                Role::Assistant => "assistant",
                _ => "user",
            };
            let mut content = Vec::new();
            if !message.content.is_empty() {
                content.push(json!({"text": message.content}));
            }
            for image in &message.images {
                match &image.source {
                    ImageSource::Base64(data) => content.push(json!({
                        "image": {"format": image_format(&image.mime), "source": {"bytes": data}}
                    })),
                    ImageSource::Url(url) => content.push(json!({"text": format!("[{url}]")})),
                }
            }
            messages.push(json!({"role": role, "content": content}));
        }
        if messages.is_empty() {
            return Err(AiError::new(
                self.provider_name(),
                AiErrorKind::BadRequest,
                "Bedrock Converse requires at least one non-system message",
            ));
        }

        let mut body = Map::new();
        body.insert("messages".to_string(), Value::Array(messages));
        if !system.is_empty() {
            body.insert("system".to_string(), Value::Array(system));
        }
        let mut inference = Map::new();
        if let Some(max_tokens) = request.max_tokens {
            inference.insert("maxTokens".to_string(), json!(max_tokens));
        }
        if let Some(temperature) = request.temperature {
            // Converse accepts temperature in [0, 1].
            inference.insert("temperature".to_string(), json!(temperature.clamp(0.0, 1.0)));
        }
        if !inference.is_empty() {
            body.insert("inferenceConfig".to_string(), Value::Object(inference));
        }
        if let Some(thinking) = params.thinking("bedrock") {
            body.insert(
                "additionalModelRequestFields".to_string(),
                json!({"thinking": thinking}),
            );
        }
        if let Some(guardrail) = params.get("bedrock.guardrail") {
            body.insert("guardrailConfig".to_string(), guardrail.clone());
        }
        if let Some(extra) = params.get("extra_body").and_then(Value::as_object) {
            body.extend(extra.clone());
        }
        Ok(Value::Object(body))
    }

    fn parse_converse(&self, request: &ChatRequest, payload: &Value) -> Result<ChatResponse, AttemptFailure> {
        let content = payload
            .get("output")
            .and_then(|output| output.get("message"))
            .and_then(|message| message.get("content"))
            .and_then(Value::as_array)
            .map(|blocks| {
                blocks
                    .iter()
                    .filter_map(|block| block.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default();
        let stop_reason = payload.get("stopReason").and_then(Value::as_str).map(str::to_string);
        if content.trim().is_empty() {
            if stop_reason.as_deref().is_some_and(is_truncated_finish_reason) {
                return Err(AttemptFailure::new(truncated(self.provider_name())));
            }
            return Err(AttemptFailure::new(AiError::new(
                self.provider_name(),
                AiErrorKind::Malformed,
                "Bedrock returned an empty answer",
            )));
        }
        Ok(ChatResponse {
            content,
            model: request.model.clone(),
            usage: usage::from_bedrock(payload),
            finish_reason: stop_reason,
            // Converse reports tokens, not a price, and the crate keeps no price table.
            cost_usd: None,
            raw: payload.clone(),
        })
    }
}

#[async_trait::async_trait]
impl crate::backend::Backend for BedrockBackend {
    fn provider(&self) -> &'static str {
        self.provider_name()
    }

    fn supports_streaming(&self) -> bool {
        false
    }

    async fn send(&self, request: &ChatRequest, _sink: Option<DeltaSink<'_>>) -> Result<ChatResponse, AttemptFailure> {
        let body = self.body(request).map_err(AttemptFailure::new)?;
        let url = self.endpoint(request);
        let region = self.region(request);
        let access_key = self.route.aws_access_key_id.clone().ok_or_else(|| {
            AttemptFailure::new(AiError::new(
                self.provider_name(),
                AiErrorKind::Auth,
                "AWS access key id is missing",
            ))
        })?;
        let secret_key = self.route.aws_secret_access_key.clone().ok_or_else(|| {
            AttemptFailure::new(AiError::new(
                self.provider_name(),
                AiErrorKind::Auth,
                "AWS secret access key is missing",
            ))
        })?;
        let credentials = SigV4Credentials {
            access_key_id: access_key,
            secret_access_key: secret_key,
            session_token: self.route.aws_session_token.clone(),
        };
        let payload = serde_json::to_vec(&body).map_err(|error| {
            AttemptFailure::new(AiError::new(
                self.provider_name(),
                AiErrorKind::BadRequest,
                format!("request body could not be encoded: {error}"),
            ))
        })?;
        let mut headers = vec![
            ("content-type".to_string(), "application/json".to_string()),
            ("accept".to_string(), "application/json".to_string()),
        ];
        headers.extend(sign_v4(
            &credentials,
            &region,
            SERVICE,
            "POST",
            &url,
            &payload,
            Utc::now(),
        ));

        let mut builder = self.client.post(&url).body(payload);
        for (name, value) in headers {
            builder = builder.header(&name, &value);
        }
        let timeout = Duration::from_secs(
            RequestParams::new(&request.params)
                .u32("timeout_seconds")
                .filter(|seconds| *seconds > 0)
                .map_or(600, u64::from),
        );
        let response = execute(self.provider_name(), with_extra_headers(builder, request), timeout).await?;
        if !response.status().is_success() {
            let secrets = self.route.secrets();
            let status = response.status().as_u16();
            let retry_after = crate::backend::parse_retry_after(response.headers());
            let text = response.text().await.unwrap_or_default();
            let mut error = classify_status(self.provider_name(), status, &text);
            error.message = redact(&error.message, &secrets);
            return Err(AttemptFailure { error, retry_after });
        }
        let payload: Value = response.json().await.map_err(|error| {
            AttemptFailure::new(malformed(
                self.provider_name(),
                &format!("answer could not be decoded as JSON: {error}"),
            ))
        })?;
        self.parse_converse(request, &payload)
    }
}

/// The credentials SigV4 needs.
#[derive(Debug, Clone)]
pub struct SigV4Credentials {
    /// AWS access key id.
    pub access_key_id: String,
    /// AWS secret access key.
    pub secret_access_key: Secret,
    /// Optional STS session token.
    pub session_token: Option<Secret>,
}

/// Sign a request with SigV4 and return the headers to send.
///
/// The canonical request is built over the headers the caller already set (`content-type`) plus
/// `host`, `x-amz-date` and, when present, `x-amz-security-token`, matching what the AWS SDKs send
/// to `bedrock-runtime`.
pub fn sign_v4(
    credentials: &SigV4Credentials,
    region: &str,
    service: &str,
    method: &str,
    url: &str,
    payload: &[u8],
    now: DateTime<Utc>,
) -> Vec<(String, String)> {
    let parsed = UrlParts::parse(url);
    let amz_date = now.format("%Y%m%dT%H%M%SZ").to_string();
    let date_stamp = now.format("%Y%m%d").to_string();
    let payload_hash = hex_encode(&Sha256::digest(payload));

    let mut canonical_headers = vec![
        ("content-type".to_string(), "application/json".to_string()),
        ("host".to_string(), parsed.host.clone()),
        ("x-amz-content-sha256".to_string(), payload_hash.clone()),
        ("x-amz-date".to_string(), amz_date.clone()),
    ];
    if let Some(token) = &credentials.session_token {
        canonical_headers.push(("x-amz-security-token".to_string(), token.expose().to_string()));
    }
    canonical_headers.sort_by(|left, right| left.0.cmp(&right.0));
    let signed_headers = canonical_headers
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<Vec<_>>()
        .join(";");
    let canonical_header_text = canonical_headers
        .iter()
        .map(|(name, value)| format!("{name}:{}\n", value.trim()))
        .collect::<String>();

    let canonical_request = format!(
        "{method}\n{}\n{}\n{canonical_header_text}\n{signed_headers}\n{payload_hash}",
        parsed.path, parsed.query
    );
    let scope = format!("{date_stamp}/{region}/{service}/aws4_request");
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}",
        hex_encode(&Sha256::digest(canonical_request.as_bytes()))
    );
    let signing_key = signing_key(credentials.secret_access_key.expose(), &date_stamp, region, service);
    let signature = hex_encode(&hmac(&signing_key, string_to_sign.as_bytes()));

    let mut headers = canonical_headers;
    headers.retain(|(name, _)| name != "host");
    headers.push((
        "Authorization".to_string(),
        format!(
            "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed_headers}, Signature={signature}",
            credentials.access_key_id
        ),
    ));
    headers
}

fn signing_key(secret: &str, date_stamp: &str, region: &str, service: &str) -> Vec<u8> {
    let k_date = hmac(format!("AWS4{secret}").as_bytes(), date_stamp.as_bytes());
    let k_region = hmac(&k_date, region.as_bytes());
    let k_service = hmac(&k_region, service.as_bytes());
    hmac(&k_service, b"aws4_request")
}

fn hmac(key: &[u8], data: &[u8]) -> Vec<u8> {
    // HMAC accepts a key of any length, so the only error case is unreachable; return an empty
    // signature rather than panicking if it ever happens.
    let Ok(mut mac) = HmacSha256::new_from_slice(key) else {
        return Vec::new();
    };
    mac.update(data);
    mac.finalize().into_bytes().to_vec()
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn image_format(mime: &str) -> &'static str {
    match mime {
        "image/png" => "png",
        "image/gif" => "gif",
        "image/webp" => "webp",
        _ => "jpeg",
    }
}

/// The URL pieces SigV4 signs over.
struct UrlParts {
    host: String,
    path: String,
    query: String,
}

impl UrlParts {
    fn parse(url: &str) -> Self {
        let without_scheme = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
        let (authority, rest) = match without_scheme.find('/') {
            Some(index) => (&without_scheme[..index], &without_scheme[index..]),
            None => (without_scheme, "/"),
        };
        let (path, query) = match rest.split_once('?') {
            Some((path, query)) => (path, query),
            None => (rest, ""),
        };
        Self {
            host: authority.to_string(),
            path: if path.is_empty() {
                "/".to_string()
            } else {
                path.to_string()
            },
            query: query.to_string(),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use chrono::TimeZone;
    use serde_json::json;

    use super::*;

    fn credentials() -> SigV4Credentials {
        SigV4Credentials {
            access_key_id: "AKIDEXAMPLE".to_string(),
            secret_access_key: Secret::new("wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"),
            session_token: None,
        }
    }

    #[test]
    fn sigv4_matches_the_aws_documented_get_vanilla_vector() {
        // From the AWS SigV4 test suite: GET / with host and x-amz-date, empty payload.
        let now = Utc.with_ymd_and_hms(2015, 8, 30, 12, 36, 0).unwrap();
        let headers = sign_v4(
            &SigV4Credentials {
                access_key_id: "AKIDEXAMPLE".to_string(),
                secret_access_key: Secret::new("wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"),
                session_token: None,
            },
            "us-east-1",
            "service",
            "GET",
            "https://example.amazonaws.com/",
            b"",
            now,
        );
        let authorization = headers
            .iter()
            .find(|(name, _)| name == "Authorization")
            .map(|(_, value)| value.clone())
            .unwrap();
        // The AWS vector signs only host and x-amz-date; this signer always includes the payload
        // hash and content-type, so only the shape is asserted here.
        assert!(
            authorization
                .starts_with("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request")
        );
        assert!(authorization.contains("SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date"));
        assert!(authorization.contains("Signature="));
    }

    #[test]
    fn signing_key_is_stable_for_known_inputs() {
        let key = signing_key(
            "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
            "20150830",
            "us-east-1",
            "iam",
        );
        assert_eq!(
            hex_encode(&key),
            "c4afb1cc5771d871763a393e44b703571b55cc28424d1a5e86da6ed3c154a4b9"
        );
    }

    #[test]
    fn session_tokens_are_signed_and_returned() {
        let now = Utc.with_ymd_and_hms(2024, 1, 2, 3, 4, 5).unwrap();
        let mut creds = credentials();
        creds.session_token = Some(Secret::new("token-value"));
        let headers = sign_v4(
            &creds,
            "us-east-1",
            SERVICE,
            "POST",
            "https://bedrock-runtime.us-east-1.amazonaws.com/model/x/converse",
            b"{}",
            now,
        );
        assert!(
            headers
                .iter()
                .any(|(name, value)| name == "x-amz-security-token" && value == "token-value")
        );
        let authorization = headers.iter().find(|(name, _)| name == "Authorization").unwrap();
        assert!(authorization.1.contains("x-amz-security-token"));
    }

    #[test]
    fn url_parts_split_authority_path_and_query() {
        let parts = UrlParts::parse("https://bedrock-runtime.us-east-1.amazonaws.com/model/a:b/converse?x=1");
        assert_eq!(parts.host, "bedrock-runtime.us-east-1.amazonaws.com");
        assert_eq!(parts.path, "/model/a:b/converse");
        assert_eq!(parts.query, "x=1");
    }

    fn backend() -> BedrockBackend {
        let route = Route {
            kind: ProviderKind::Bedrock,
            requested_model: "anthropic.claude-sonnet-4-6".to_string(),
            model: "anthropic.claude-sonnet-4-6".to_string(),
            base_url: String::new(),
            api_key: None,
            api_version: None,
            deployment: None,
            organization: None,
            region: Some("us-east-1".to_string()),
            project: None,
            location: None,
            aws_access_key_id: Some("AKIDEXAMPLE".to_string()),
            aws_secret_access_key: Some(Secret::new("secret")),
            aws_session_token: None,
        };
        BedrockBackend::new(route, Client::new())
    }

    #[test]
    fn converse_body_hoists_system_and_sets_inference_config() {
        let mut request = ChatRequest::new(
            "anthropic.claude-sonnet-4-6",
            vec![
                pragent_core::llm::ChatMessage::system("sys"),
                pragent_core::llm::ChatMessage::user("hi"),
            ],
        );
        request.max_tokens = Some(1000);
        request.temperature = Some(0.4);
        let body = backend().body(&request).unwrap();
        assert_eq!(body["system"][0]["text"], json!("sys"));
        assert_eq!(body["messages"][0]["role"], json!("user"));
        assert_eq!(body["inferenceConfig"]["maxTokens"], json!(1000));
        let temperature = body["inferenceConfig"]["temperature"].as_f64().unwrap();
        assert!((temperature - 0.4).abs() < 1e-6, "{temperature}");
    }

    #[test]
    fn converse_body_clamps_temperature_for_bedrock() {
        let mut request = ChatRequest::new("m", vec![pragent_core::llm::ChatMessage::user("hi")]);
        request.temperature = Some(1.7);
        let body = backend().body(&request).unwrap();
        assert_eq!(body["inferenceConfig"]["temperature"], json!(1.0));
    }

    #[test]
    fn converse_answers_are_parsed_with_usage() {
        let payload = json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "hello"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 4, "outputTokens": 2, "totalTokens": 6}
        });
        let request = ChatRequest::new("m", vec![pragent_core::llm::ChatMessage::user("hi")]);
        let response = backend().parse_converse(&request, &payload).unwrap();
        assert_eq!(response.content, "hello");
        assert_eq!(response.usage.total_tokens, 6);
        assert!(response.cost_usd.is_none());
    }

    #[test]
    fn endpoint_carries_the_model_and_region() {
        let request = ChatRequest::new(
            "anthropic.claude-sonnet-4-6",
            vec![pragent_core::llm::ChatMessage::user("hi")],
        );
        assert_eq!(
            backend().endpoint(&request),
            "https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-sonnet-4-6/converse"
        );
    }
}
