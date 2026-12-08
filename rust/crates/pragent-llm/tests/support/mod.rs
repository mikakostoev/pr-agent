//! Shared helpers for the wiremock-backed backend tests.
//!
//! Every test drives a real [`pragent_llm::LlmClient`] against a local `wiremock` server, so the
//! request body, the headers, the retry path and the response parsing are all exercised without a
//! network call or a credential.

#![allow(dead_code, clippy::unwrap_used)]

use std::sync::Arc;

use pragent_llm::policy::{Policy, PolicyConfig};
use pragent_llm::testkit::JsonSettings;
use pragent_llm::{LlmClient, LlmSettings};
use serde_json::{Value, json};

/// Build a settings snapshot from a JSON literal.
pub fn settings(value: Value) -> LlmSettings {
    LlmSettings::new(Arc::new(JsonSettings::new(value)))
}

/// Build a client whose retries wait milliseconds instead of seconds.
pub fn client(value: Value) -> LlmClient {
    let settings = settings(value);
    let policy = Policy::new(PolicyConfig::from_settings(&settings).without_delays());
    LlmClient::with_policy(settings, policy).unwrap()
}

/// Settings for an OpenAI-compatible endpoint at `base`.
pub fn openai_settings(base: &str) -> Value {
    json!({
        "config": {"model": "gpt-4o-mini"},
        "openai": {"key": "sk-test-key", "api_base": base}
    })
}

/// An OpenAI chat-completion payload.
pub fn completion(content: &str, model: &str) -> Value {
    json!({
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}
    })
}

/// An Anthropic Messages payload.
pub fn anthropic_message(content: &str) -> Value {
    json!({
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": content}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 9, "output_tokens": 3}
    })
}

/// The request bodies a mock server received, in order.
pub async fn received_bodies(server: &wiremock::MockServer) -> Vec<Value> {
    server
        .received_requests()
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|request| serde_json::from_slice(&request.body).unwrap_or(Value::Null))
        .collect()
}

/// The `Authorization` header of every received request.
pub async fn received_authorization(server: &wiremock::MockServer) -> Vec<String> {
    server
        .received_requests()
        .await
        .unwrap_or_default()
        .into_iter()
        .filter_map(|request| {
            request
                .headers
                .get("authorization")
                .and_then(|value| value.to_str().ok())
                .map(str::to_string)
        })
        .collect()
}
