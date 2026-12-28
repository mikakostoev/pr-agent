//! The model-handler port.

use async_trait::async_trait;

use crate::llm::{AiError, ChatRequest, ChatResponse};

/// Receives streamed answer deltas as the model produces them.
pub type DeltaSink<'a> = Box<dyn FnMut(&str) + Send + 'a>;

/// One model backend.
///
/// Python has one handler class per SDK family (`LiteLLMAIHandler`, `OpenAI`, `LangChain`) with
/// the same `chat_completion` contract; the port keeps one entry point and lets
/// `ChatRequest::params` carry backend extras.
#[async_trait]
pub trait AiHandler: Send + Sync {
    /// Backend identifier used in logs and telemetry, for example `litellm` or `openai`.
    fn name(&self) -> &'static str;

    /// Run one completion to the end.
    async fn complete(&self, request: ChatRequest) -> Result<ChatResponse, AiError>;

    /// Whether [`AiHandler::complete_streaming`] is a real stream rather than a fallback.
    fn supports_streaming(&self) -> bool {
        false
    }

    /// Run one completion, forwarding deltas to `on_delta` when the backend supports it.
    ///
    /// The default implementation performs a normal call and reports the whole answer once, so a
    /// backend without streaming still satisfies the contract.
    async fn complete_streaming(
        &self,
        request: ChatRequest,
        mut on_delta: DeltaSink<'_>,
    ) -> Result<ChatResponse, AiError> {
        let response = self.complete(request).await?;
        on_delta(&response.content);
        Ok(response)
    }
}
