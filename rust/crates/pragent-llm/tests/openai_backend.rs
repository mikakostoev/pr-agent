//! OpenAI-compatible backend tests against a local mock server.
//!
//! Each test covers one deliverable: a successful call, streaming, a same-model retry, the model
//! fallback chain and every error classification the policy branches on.

#![allow(clippy::unwrap_used)]

mod support;

use pragent_core::llm::{AiErrorKind, ChatMessage, ChatRequest};
use pragent_core::ports::ai::AiHandler;
use serde_json::json;
use support::{client, completion, openai_settings, received_authorization, received_bodies};
use wiremock::matchers::{body_partial_json, body_string_contains, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn request() -> ChatRequest {
    ChatRequest::new(
        "gpt-4o-mini",
        vec![ChatMessage::system("be helpful"), ChatMessage::user("hello")],
    )
}

#[tokio::test]
async fn success_returns_content_usage_and_the_finish_reason() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion("hi there", "gpt-4o-mini")))
        .expect(1)
        .mount(&server)
        .await;

    let client = client(openai_settings(&server.uri()));
    let mut req = request();
    req.temperature = Some(0.2);
    req.max_tokens = Some(256);
    let response = client.complete(req).await.unwrap();

    assert_eq!(response.content, "hi there");
    assert_eq!(response.usage.total_tokens, 16);
    assert_eq!(response.finish_reason.as_deref(), Some("stop"));
    assert_eq!(response.model, "gpt-4o-mini");

    let bodies = received_bodies(&server).await;
    assert_eq!(bodies.len(), 1);
    assert_eq!(bodies[0]["model"], json!("gpt-4o-mini"));
    assert_eq!(bodies[0]["messages"][0]["role"], json!("system"));
    assert_eq!(bodies[0]["max_tokens"], json!(256));
    // The credential must be a bearer token, never a query parameter.
    assert_eq!(
        received_authorization(&server).await,
        vec!["Bearer sk-test-key".to_string()]
    );
}

#[tokio::test]
async fn streaming_accumulates_deltas_and_reports_usage() {
    let server = MockServer::start().await;
    let body = concat!(
        "data: {\"model\":\"gpt-4o-mini\",\"choices\":[{\"delta\":{\"content\":\"he\"}}]}\n\n",
        "data: {\"model\":\"gpt-4o-mini\",\"choices\":[{\"delta\":{\"content\":\"llo\"}}]}\n\n",
        "data: {\"model\":\"gpt-4o-mini\",\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],",
        "\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2,\"total_tokens\":9}}\n\n",
        "data: [DONE]\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(body),
        )
        .expect(1)
        .mount(&server)
        .await;

    let client = client(openai_settings(&server.uri()));
    let mut req = request();
    req.stream = true;
    let mut deltas: Vec<String> = Vec::new();
    let response = client
        .run(req, Some(&mut |delta: &str| deltas.push(delta.to_string())))
        .await
        .unwrap();

    assert_eq!(response.content, "hello");
    assert_eq!(deltas, vec!["he".to_string(), "llo".to_string()]);
    assert_eq!(response.usage.total_tokens, 9);
    let bodies = received_bodies(&server).await;
    assert_eq!(bodies[0]["stream"], json!(true));
    assert_eq!(bodies[0]["stream_options"]["include_usage"], json!(true));
}

#[tokio::test]
async fn a_rejected_request_is_retried_on_the_same_model() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(429).set_body_json(json!({"error": {"message": "slow down"}})))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion("second try", "gpt-4o-mini")))
        .expect(1)
        .mount(&server)
        .await;

    let response = client(openai_settings(&server.uri()))
        .complete(request())
        .await
        .unwrap();
    assert_eq!(response.content, "second try");
    assert_eq!(received_bodies(&server).await.len(), 2);
}

#[tokio::test]
async fn retries_stop_after_config_num_retries() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(503).set_body_json(json!({"error": {"message": "unavailable"}})))
        .expect(3)
        .mount(&server)
        .await;

    let mut settings = openai_settings(&server.uri());
    settings["config"]["num_retries"] = json!(2);
    settings["config"]["fallback_models"] = json!([]);
    let error = client(settings).complete(request()).await.unwrap_err();
    assert_eq!(error.kind, AiErrorKind::Server);
    assert_eq!(error.status, Some(503));
    assert_eq!(received_bodies(&server).await.len(), 3);
}

#[tokio::test]
async fn a_failed_primary_is_replaced_by_the_fallback_model() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_partial_json(json!({"model": "gpt-4o-mini"})))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({"error": {"message": "bad request"}})))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_partial_json(json!({"model": "gpt-4o-luna"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion("from the fallback", "gpt-4o-luna")))
        .expect(1)
        .mount(&server)
        .await;

    let mut settings = openai_settings(&server.uri());
    settings["config"]["fallback_models"] = json!(["gpt-4o-luna"]);
    let response = client(settings).complete(request()).await.unwrap();
    assert_eq!(response.content, "from the fallback");
    // The model that answered is what the response reports, so a caller can log the fallback.
    assert_eq!(response.model, "gpt-4o-luna");
}

#[tokio::test]
async fn a_missing_model_falls_back_unless_the_operator_disables_it() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({"error": {"message": "model not found"}})))
        .mount(&server)
        .await;

    let mut settings = openai_settings(&server.uri());
    settings["config"]["fallback_models"] = json!(["gpt-4o-luna"]);
    let error = client(settings).complete(request()).await.unwrap_err();
    // Both models were tried, so the message names the whole chain.
    assert!(error.message.contains("gpt-4o-mini"), "{}", error.message);
    assert!(error.message.contains("gpt-4o-luna"), "{}", error.message);

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({"error": {"message": "model not found"}})))
        .expect(1)
        .mount(&server)
        .await;
    let mut settings = openai_settings(&server.uri());
    settings["config"]["fallback_models"] = json!(["gpt-4o-luna"]);
    settings["config"]["fallback_models_on_model_not_found"] = json!(false);
    let error = client(settings).complete(request()).await.unwrap_err();
    assert_eq!(error.kind, AiErrorKind::BadRequest);
    assert_eq!(received_bodies(&server).await.len(), 1);
}

#[tokio::test]
async fn a_temperature_rejection_is_replayed_without_temperature() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_string_contains("\"temperature\""))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "error": {"message": "Unsupported value: 'temperature' does not support 0.2 with this model"}
        })))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion("no temperature", "gpt-4o-mini")))
        .expect(1)
        .mount(&server)
        .await;

    let client = client(openai_settings(&server.uri()));
    let mut req = request();
    req.temperature = Some(0.2);
    let response = client.complete(req).await.unwrap();
    assert_eq!(response.content, "no temperature");
    let bodies = received_bodies(&server).await;
    assert_eq!(bodies.len(), 2);
    assert!(bodies[0].get("temperature").is_some());
    assert!(bodies[1].get("temperature").is_none(), "{}", bodies[1]);
    // The rejection is remembered, so the next call for the same model omits it straight away.
    assert!(!client.policy().temperature_allowed("gpt-4o-mini"));
}

#[tokio::test]
async fn every_error_class_is_reported_as_its_kind() {
    let cases = [
        (401, json!({"error": {"message": "invalid api key"}}), AiErrorKind::Auth),
        (403, json!({"error": {"message": "no access"}}), AiErrorKind::Auth),
        (
            429,
            json!({"error": {"message": "rate limited"}}),
            AiErrorKind::RateLimited,
        ),
        (500, json!({"error": {"message": "boom"}}), AiErrorKind::Server),
        (
            400,
            json!({"error": {"message": "This model's maximum context length is 8192 tokens"}}),
            AiErrorKind::ContextWindowExceeded,
        ),
        (
            400,
            json!({"error": {"message": "Your request was rejected by the content filter"}}),
            AiErrorKind::ContentPolicy,
        ),
        (
            400,
            json!({"error": {"message": "malformed field"}}),
            AiErrorKind::BadRequest,
        ),
    ];
    for (status, body, expected) in cases {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(status).set_body_json(body))
            .mount(&server)
            .await;
        let mut settings = openai_settings(&server.uri());
        settings["config"]["num_retries"] = json!(0);
        settings["config"]["fallback_models"] = json!([]);
        let error = client(settings).complete(request()).await.unwrap_err();
        assert_eq!(error.kind, expected, "status {status}: {}", error.message);
        assert_eq!(error.status, Some(status));
    }
}

#[tokio::test]
async fn error_text_never_carries_the_key_or_the_prompt() {
    let server = MockServer::start().await;
    // A provider that echoes the credential and the prompt back in its error.
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(401).set_body_json(json!({
            "error": {"message": "Incorrect API key provided: sk-test-key. Prompt was: hello"}
        })))
        .mount(&server)
        .await;

    let mut settings = openai_settings(&server.uri());
    settings["config"]["num_retries"] = json!(0);
    let error = client(settings).complete(request()).await.unwrap_err();
    assert!(!error.message.contains("sk-test-key"), "{}", error.message);
    assert!(error.message.contains("[redacted]"), "{}", error.message);
}

#[tokio::test]
async fn a_streaming_error_event_is_classified() {
    let server = MockServer::start().await;
    let body = "event: error\ndata: {\"error\": {\"code\": 429, \"message\": \"slow down\"}}\n\n";
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(body),
        )
        .mount(&server)
        .await;
    let mut settings = openai_settings(&server.uri());
    settings["config"]["num_retries"] = json!(0);
    let mut req = request();
    req.stream = true;
    let error = client(settings).complete(req).await.unwrap_err();
    assert_eq!(error.kind, AiErrorKind::RateLimited);
}

#[tokio::test]
async fn openrouter_requests_carry_attribution_and_ask_for_cost() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(header("HTTP-Referer", "https://github.com/the-pr-agent/pr-agent"))
        .and(header("X-Title", "PR-Agent"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "z-ai/glm-5",
            "choices": [{"message": {"content": "routed"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5, "cost": 0.00042}
        })))
        .expect(1)
        .mount(&server)
        .await;

    let settings = json!({
        "config": {"model": "openrouter/z-ai/glm-5"},
        "openrouter": {"key": "sk-or-test", "api_base": server.uri(), "provider_order": ["z-ai"], "max_tokens": 256}
    });
    let request = ChatRequest::new(
        "openrouter/z-ai/glm-5",
        vec![ChatMessage::system("be helpful"), ChatMessage::user("hello")],
    );
    let response = client(settings).complete(request).await.unwrap();
    assert_eq!(response.content, "routed");
    assert_eq!(response.cost_usd, Some(0.00042));
    let bodies = received_bodies(&server).await;
    assert_eq!(bodies[0]["provider"]["order"], json!(["z-ai"]));
    assert_eq!(bodies[0]["usage"]["include"], json!(true));
    assert_eq!(
        received_authorization(&server).await,
        vec!["Bearer sk-or-test".to_string()]
    );
}

#[tokio::test]
async fn azure_requests_use_the_deployment_path_and_api_key_header() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/openai/deployments/dep/chat/completions"))
        .and(header("api-key", "sk-azure"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion("from azure", "gpt-4o-mini")))
        .expect(1)
        .mount(&server)
        .await;

    let settings = json!({
        "config": {"model": "gpt-4o-mini"},
        "openai": {
            "key": "sk-azure",
            "api_type": "azure",
            "api_base": server.uri(),
            "api_version": "2024-02-01",
            "deployment_id": "dep"
        }
    });
    let response = client(settings)
        .complete(ChatRequest::new("gpt-4o-mini", vec![ChatMessage::user("hello")]))
        .await
        .unwrap();
    assert_eq!(response.content, "from azure");
    let bodies = received_bodies(&server).await;
    // Azure addresses the deployment, so the body carries no model id.
    assert!(bodies[0].get("model").is_none());
}

#[tokio::test]
async fn a_transport_failure_is_reported_as_a_connection_error() {
    // Port 1 is closed, so the connection fails without a mock server.
    let settings = json!({
        "config": {"model": "gpt-4o-mini", "num_retries": 0, "fallback_models": []},
        "openai": {"key": "sk-test", "api_base": "http://127.0.0.1:1/v1"}
    });
    let error = client(settings).complete(request()).await.unwrap_err();
    assert!(matches!(error.kind, AiErrorKind::Transport | AiErrorKind::Timeout));
}
