//! Bedrock and Vertex tests against a local mock server.
//!
//! The requests are signed/authenticated for real, but the host is redirected to `wiremock` through
//! `params["bedrock.endpoint"]` / `params["vertex.endpoint"]`, so no AWS or Google account is
//! touched. What is *not* covered without credentials: a live SigV4 acceptance check and a live
//! OAuth token exchange.

#![cfg(all(feature = "bedrock", feature = "vertex"))]
#![allow(clippy::unwrap_used)]

mod support;

use pragent_core::llm::{AiErrorKind, ChatMessage, ChatRequest};
use pragent_core::ports::ai::AiHandler;
use serde_json::json;
use support::{client, received_bodies};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn bedrock_request(endpoint: &str) -> ChatRequest {
    let mut request = ChatRequest::new(
        "bedrock/anthropic.claude-sonnet-4-6",
        vec![ChatMessage::system("be careful"), ChatMessage::user("hello")],
    );
    request.max_tokens = Some(512);
    request.temperature = Some(0.2);
    request.params = json!({"bedrock": {"endpoint": endpoint}});
    request
}

fn bedrock_settings() -> serde_json::Value {
    json!({
        "config": {"model": "bedrock/anthropic.claude-sonnet-4-6"},
        "aws": {
            "AWS_ACCESS_KEY_ID": "AKIDEXAMPLE",
            "AWS_SECRET_ACCESS_KEY": "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
            "AWS_REGION_NAME": "us-east-1"
        }
    })
}

#[tokio::test]
async fn bedrock_requests_are_signed_and_parsed() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/model/anthropic.claude-sonnet-4-6/converse"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "from bedrock"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 8, "outputTokens": 2, "totalTokens": 10}
        })))
        .expect(1)
        .mount(&server)
        .await;

    let response = client(bedrock_settings())
        .complete(bedrock_request(&server.uri()))
        .await
        .unwrap();
    assert_eq!(response.content, "from bedrock");
    assert_eq!(response.usage.total_tokens, 10);

    let requests = server.received_requests().await.unwrap();
    let authorization = requests[0]
        .headers
        .get("authorization")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    assert!(
        authorization.starts_with("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/"),
        "{authorization}"
    );
    assert!(
        authorization.contains("/us-east-1/bedrock/aws4_request"),
        "{authorization}"
    );
    assert!(authorization.contains("SignedHeaders="), "{authorization}");
    assert!(requests[0].headers.get("x-amz-date").is_some());
}

#[tokio::test]
async fn bedrock_server_errors_are_retried_and_reported() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/model/anthropic.claude-sonnet-4-6/converse"))
        .respond_with(ResponseTemplate::new(500).set_body_json(json!({"message": "internal error"})))
        .expect(2)
        .mount(&server)
        .await;

    let mut settings = bedrock_settings();
    settings["config"]["num_retries"] = json!(1);
    settings["config"]["fallback_models"] = json!([]);
    let error = client(settings)
        .complete(bedrock_request(&server.uri()))
        .await
        .unwrap_err();
    assert_eq!(error.kind, AiErrorKind::Server);
    assert_eq!(received_bodies(&server).await.len(), 2);
}

#[tokio::test]
async fn bedrock_reports_a_guardrail_block_as_a_content_policy_failure() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/model/anthropic.claude-sonnet-4-6/converse"))
        .respond_with(ResponseTemplate::new(403).set_body_json(json!({
            "message": "guardrail intervened: the request was blocked"
        })))
        .mount(&server)
        .await;
    let mut settings = bedrock_settings();
    settings["config"]["num_retries"] = json!(0);
    let error = client(settings)
        .complete(bedrock_request(&server.uri()))
        .await
        .unwrap_err();
    assert_eq!(error.kind, AiErrorKind::ContentPolicy);
}

fn vertex_request(endpoint: &str) -> ChatRequest {
    let mut request = ChatRequest::new("vertex_ai/gemini-2.5-pro", vec![ChatMessage::user("hello")]);
    request.max_tokens = Some(256);
    request.params = json!({"vertex": {"endpoint": endpoint}});
    request
}

fn vertex_settings() -> serde_json::Value {
    json!({
        "config": {"model": "vertex_ai/gemini-2.5-pro"},
        "vertexai": {
            "vertex_project": "proj",
            "vertex_location": "us-central1",
            "access_token": "ya29.test-token"
        }
    })
}

#[tokio::test]
async fn vertex_requests_carry_a_bearer_token_and_parse_gemini_answers() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(
            "/v1/projects/proj/locations/us-central1/publishers/google/models/gemini-2.5-pro:generateContent",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{"content": {"parts": [{"text": "from vertex"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 3, "totalTokenCount": 7}
        })))
        .expect(1)
        .mount(&server)
        .await;

    let response = client(vertex_settings())
        .complete(vertex_request(&server.uri()))
        .await
        .unwrap();
    assert_eq!(response.content, "from vertex");
    assert_eq!(response.usage.total_tokens, 7);

    let requests = server.received_requests().await.unwrap();
    assert_eq!(
        requests[0].headers.get("authorization").unwrap().to_str().unwrap(),
        "Bearer ya29.test-token"
    );
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert_eq!(body["generationConfig"]["maxOutputTokens"], json!(256));
}

#[tokio::test]
async fn vertex_quota_errors_are_rate_limited() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(
            "/v1/projects/proj/locations/us-central1/publishers/google/models/gemini-2.5-pro:generateContent",
        ))
        .respond_with(ResponseTemplate::new(429).set_body_json(json!({
            "error": {"code": 429, "message": "Quota exceeded"}
        })))
        .mount(&server)
        .await;
    let mut settings = vertex_settings();
    settings["config"]["num_retries"] = json!(0);
    settings["config"]["fallback_models"] = json!([]);
    let error = client(settings)
        .complete(vertex_request(&server.uri()))
        .await
        .unwrap_err();
    assert_eq!(error.kind, AiErrorKind::RateLimited);
}

#[tokio::test]
async fn a_vertex_request_without_a_token_fails_as_auth() {
    let settings = json!({
        "config": {"model": "vertex_ai/gemini-2.5-pro", "fallback_models": []},
        "vertexai": {"vertex_project": "proj", "vertex_location": "us-central1"}
    });
    let error = client(settings)
        .complete(ChatRequest::new(
            "vertex_ai/gemini-2.5-pro",
            vec![ChatMessage::user("hello")],
        ))
        .await
        .unwrap_err();
    assert_eq!(error.kind, AiErrorKind::Auth);
}
