//! Cross-backend policy: the model chain, `Unsupported` handling and the trait object.

#![allow(clippy::unwrap_used)]

mod support;

use std::sync::Arc;

use pragent_core::llm::{AiErrorKind, ChatMessage, ChatRequest};
use pragent_core::ports::ai::AiHandler;
use serde_json::json;
use support::{anthropic_message, client, completion, openai_settings};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn request(model: &str) -> ChatRequest {
    ChatRequest::new(model, vec![ChatMessage::user("hello")])
}

#[tokio::test]
async fn a_configured_provider_outside_the_m1_list_is_unsupported_and_never_falls_back() {
    // No `openai.api_base`: an unknown `vendor/model` prefix is then a backend this build lacks,
    // which D3 says must fail loudly instead of being sent somewhere else.
    let mut settings = json!({
        "config": {"model": "cohere/command-r", "fallback_models": ["gpt-4o-mini"]},
        "openai": {"key": "sk-test"}
    });
    settings["config"]["num_retries"] = json!(0);
    let error = client(settings)
        .complete(request("cohere/command-r"))
        .await
        .unwrap_err();
    assert_eq!(error.kind, AiErrorKind::Unsupported);
}

#[tokio::test]
async fn the_chain_can_cross_providers_and_reports_the_model_that_answered() {
    let openai = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({"error": {"message": "model not found"}})))
        .expect(1)
        .mount(&openai)
        .await;
    let anthropic = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_message("from claude")))
        .expect(1)
        .mount(&anthropic)
        .await;

    let settings = json!({
        "config": {
            "model": "gpt-4o-mini",
            "fallback_models": ["anthropic/claude-sonnet-4-6"]
        },
        "openai": {"key": "sk-test", "api_base": openai.uri()},
        "anthropic": {"key": "sk-ant-test", "api_base": anthropic.uri()}
    });
    let response = client(settings).complete(request("gpt-4o-mini")).await.unwrap();
    assert_eq!(response.content, "from claude");
    assert_eq!(response.model, "claude-sonnet-4-6");
}

#[tokio::test]
async fn an_empty_request_model_uses_config_model() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion("configured", "gpt-4o-mini")))
        .expect(1)
        .mount(&server)
        .await;

    let client = client(openai_settings(&server.uri()));
    assert_eq!(client.model_chain().unwrap(), vec!["gpt-4o-mini".to_string()]);
    let response = client.complete(request("")).await.unwrap();
    assert_eq!(response.content, "configured");
}

#[tokio::test]
async fn the_client_is_usable_through_the_port_trait_object() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion("through the trait", "gpt-4o-mini")))
        .mount(&server)
        .await;

    let handler: Arc<dyn AiHandler> = Arc::new(client(openai_settings(&server.uri())));
    assert_eq!(handler.name(), "pragent-llm");
    assert!(handler.supports_streaming());
    let response = handler.complete(request("gpt-4o-mini")).await.unwrap();
    assert_eq!(response.content, "through the trait");
}

#[tokio::test]
async fn attribution_fields_reach_the_provider_when_enabled() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion("attributed", "gpt-4o-mini")))
        .expect(1)
        .mount(&server)
        .await;

    let mut settings = openai_settings(&server.uri());
    settings["config"]["add_user_to_requests"] = json!(true);
    settings["litellm"]["add_session_id_to_requests"] = json!(true);
    let mut request = request("gpt-4o-mini");
    request.params = json!({"context": {
        "command": "review",
        "pr_url": "https://github.com/o/r/pull/12"
    }});
    client(settings).complete(request).await.unwrap();

    let bodies = support::received_bodies(&server).await;
    let user = bodies[0]["user"].as_str().unwrap();
    assert!(user.contains("\"command\":\"review\""), "{user}");
    assert!(user.contains("pull/12"), "{user}");
}
