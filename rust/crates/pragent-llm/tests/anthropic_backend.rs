//! Anthropic backend tests against a local mock server.
//!
//! Covers the three things the Messages API does differently — system hoisting, a mandatory
//! output cap and cache-control blocks — plus streaming and the error classification.

#![allow(clippy::unwrap_used)]

mod support;

use pragent_core::llm::{AiErrorKind, ChatMessage, ChatRequest, Role};
use pragent_core::ports::ai::AiHandler;
use serde_json::json;
use support::{anthropic_message, client, received_bodies};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn anthropic_settings(base: &str) -> serde_json::Value {
    json!({
        "config": {"model": "claude-sonnet-4-6"},
        "anthropic": {"key": "sk-ant-test", "api_base": base}
    })
}

fn request() -> ChatRequest {
    ChatRequest::new(
        "claude-sonnet-4-6",
        vec![
            ChatMessage::system("be careful"),
            ChatMessage::user("hello"),
            ChatMessage::new(Role::Assistant, "hi"),
            ChatMessage::user("again"),
        ],
    )
}

#[tokio::test]
async fn success_hoists_the_system_prompt_and_sends_a_cap() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(header("x-api-key", "sk-ant-test"))
        .and(header("anthropic-version", "2023-06-01"))
        .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_message("answered")))
        .expect(1)
        .mount(&server)
        .await;

    let mut req = request();
    req.temperature = Some(0.2);
    let response = client(anthropic_settings(&server.uri())).complete(req).await.unwrap();
    assert_eq!(response.content, "answered");
    assert_eq!(response.usage.total_tokens, 12);
    assert_eq!(response.finish_reason.as_deref(), Some("end_turn"));

    let bodies = received_bodies(&server).await;
    assert_eq!(bodies[0]["system"], json!("be careful"));
    // The system prompt is not repeated as a message.
    let messages = bodies[0]["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0]["role"], json!("user"));
    assert_eq!(bodies[0]["max_tokens"], json!(4096));
}

#[tokio::test]
async fn streaming_joins_text_deltas_and_reads_usage_from_the_events() {
    let server = MockServer::start().await;
    let body = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-sonnet-4-6\",\"usage\":{\"input_tokens\":11,\"output_tokens\":1}}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"hel\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"lo\"}}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(body),
        )
        .expect(1)
        .mount(&server)
        .await;

    let mut req = request();
    req.stream = true;
    let mut deltas: Vec<String> = Vec::new();
    let response = client(anthropic_settings(&server.uri()))
        .run(req, Some(&mut |delta: &str| deltas.push(delta.to_string())))
        .await
        .unwrap();

    assert_eq!(response.content, "hello");
    assert_eq!(deltas, vec!["hel".to_string(), "lo".to_string()]);
    assert_eq!(response.usage.prompt_tokens, 11);
    assert_eq!(response.usage.completion_tokens, 5);
    assert_eq!(response.finish_reason.as_deref(), Some("end_turn"));
}

#[tokio::test]
async fn cache_control_and_thinking_params_reach_the_body() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_message("cached")))
        .expect(1)
        .mount(&server)
        .await;

    let mut req = request();
    req.params = json!({
        "anthropic": {
            "cache_control": [{"location": "system"}],
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "beta": ["interleaved-thinking-2025-05-14"]
        }
    });
    let response = client(anthropic_settings(&server.uri())).complete(req).await.unwrap();
    assert_eq!(response.content, "cached");

    let bodies = received_bodies(&server).await;
    assert_eq!(bodies[0]["system"][0]["cache_control"]["type"], json!("ephemeral"));
    assert_eq!(bodies[0]["thinking"]["budget_tokens"], json!(2048));
}

#[tokio::test]
async fn a_rate_limit_is_retried_and_then_reported() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(429).set_body_json(json!({
            "type": "error",
            "error": {"type": "rate_limit_error", "message": "slow down"}
        })))
        .expect(2)
        .mount(&server)
        .await;

    let mut settings = anthropic_settings(&server.uri());
    settings["config"]["num_retries"] = json!(1);
    settings["config"]["fallback_models"] = json!([]);
    let error = client(settings).complete(request()).await.unwrap_err();
    assert_eq!(error.kind, AiErrorKind::RateLimited);
    assert_eq!(error.status, Some(429));
    assert_eq!(received_bodies(&server).await.len(), 2);
}

#[tokio::test]
async fn a_context_window_rejection_is_classified_and_does_not_retry() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "prompt is too long: 250000 tokens"}
        })))
        .expect(1)
        .mount(&server)
        .await;

    let mut settings = anthropic_settings(&server.uri());
    settings["config"]["fallback_models"] = json!([]);
    let error = client(settings).complete(request()).await.unwrap_err();
    assert_eq!(error.kind, AiErrorKind::ContextWindowExceeded);
}

#[tokio::test]
async fn an_authentication_error_hides_the_key() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(401).set_body_json(json!({
            "type": "error",
            "error": {"type": "authentication_error", "message": "invalid x-api-key sk-ant-test"}
        })))
        .mount(&server)
        .await;

    let mut settings = anthropic_settings(&server.uri());
    settings["config"]["num_retries"] = json!(0);
    let error = client(settings).complete(request()).await.unwrap_err();
    assert_eq!(error.kind, AiErrorKind::Auth);
    assert!(!error.message.contains("sk-ant-test"), "{}", error.message);
}

#[tokio::test]
async fn a_missing_anthropic_key_fails_before_any_request() {
    let settings = json!({"config": {"model": "anthropic/claude-sonnet-4-6"}, "anthropic": {}});
    let error = client(settings)
        .complete(ChatRequest::new(
            "anthropic/claude-sonnet-4-6",
            vec![ChatMessage::user("hello")],
        ))
        .await
        .unwrap_err();
    assert_eq!(error.kind, AiErrorKind::Auth);
    assert!(error.message.contains("anthropic.key"));
}
