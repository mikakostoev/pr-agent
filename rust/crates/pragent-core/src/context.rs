//! Request-scoped state, replacing Python's `starlette_context`.
//!
//! A webhook must not observe another webhook's repository settings, so the settings snapshot
//! for a request travels with the request instead of living in a process-wide cache. Python does
//! this with `starlette_context`; this module does it with a Tokio task-local, which has the same
//! "follows the async call chain" property without a middleware.

use std::future::Future;
use std::sync::Arc;

use serde_json::Value;

use crate::error::{PragentError, Result};

/// Values that belong to one command invocation.
#[derive(Debug, Clone, Default)]
pub struct RequestContext {
    /// Identifier used in logs and telemetry, matching the Python `request_id`.
    pub request_id: String,
    /// The command being run, when dispatch already resolved one.
    pub command: Option<String>,
    /// The provider identifier, when a provider is already selected.
    pub provider: Option<String>,
    /// The resolved settings snapshot for this request.
    pub settings: Option<Arc<Value>>,
}

impl RequestContext {
    /// A context with only an identifier.
    pub fn new(request_id: impl Into<String>) -> Self {
        Self {
            request_id: request_id.into(),
            ..Self::default()
        }
    }

    /// Attach the command name.
    #[must_use]
    pub fn with_command(mut self, command: impl Into<String>) -> Self {
        self.command = Some(command.into());
        self
    }

    /// Attach the provider identifier.
    #[must_use]
    pub fn with_provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    /// Attach the settings snapshot a request resolved.
    #[must_use]
    pub fn with_settings(mut self, settings: Arc<Value>) -> Self {
        self.settings = Some(settings);
        self
    }

    /// The settings snapshot, or an error when the caller reads it outside a request.
    pub fn settings(&self) -> Result<&Value> {
        self.settings.as_deref().ok_or(PragentError::MissingRequestContext)
    }
}

tokio::task_local! {
    static CURRENT: RequestContext;
}

/// Run `future` with `context` visible to every nested call.
pub async fn with_request_context<F, T>(context: RequestContext, future: F) -> T
where
    F: Future<Output = T>,
{
    CURRENT.scope(context, future).await
}

/// The current context, when a request is in scope.
pub fn current() -> Option<RequestContext> {
    CURRENT.try_with(Clone::clone).ok()
}

/// The current context, or [`PragentError::MissingRequestContext`].
pub fn require() -> Result<RequestContext> {
    current().ok_or(PragentError::MissingRequestContext)
}

/// The current request id, or `None` outside a request.
pub fn request_id() -> Option<String> {
    current().map(|context| context.request_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_is_none_outside_a_request() {
        assert!(current().is_none());
        assert!(matches!(require(), Err(PragentError::MissingRequestContext)));
    }

    #[tokio::test]
    async fn context_follows_the_async_call_chain() {
        let context = RequestContext::new("req-1").with_command("review");
        let observed =
            with_request_context(context, async { tokio::spawn(async { request_id() }).await.unwrap() }).await;
        // A spawned task does not inherit the scope; Python's contextvar behaves the same way
        // for `asyncio.create_task` unless the caller copies the context explicitly.
        assert!(observed.is_none());
        assert!(current().is_none());
    }

    #[tokio::test]
    async fn nested_calls_see_the_same_request() {
        let context = RequestContext::new("req-2").with_provider("github");
        let provider = with_request_context(context, async {
            let inner = current().unwrap();
            assert_eq!(inner.request_id, "req-2");
            inner.provider.clone()
        })
        .await;
        assert_eq!(provider.as_deref(), Some("github"));
    }

    #[tokio::test]
    async fn concurrent_requests_do_not_observe_each_other() {
        let first = with_request_context(RequestContext::new("a"), async {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            request_id()
        });
        let second = with_request_context(RequestContext::new("b"), async { request_id() });
        let (first, second) = tokio::join!(first, second);
        assert_eq!(first.as_deref(), Some("a"));
        assert_eq!(second.as_deref(), Some("b"));
    }

    #[test]
    fn settings_are_required_for_setting_reads() {
        let context = RequestContext::new("req-3");
        assert!(context.settings().is_err());
        let with_settings = context.with_settings(Arc::new(serde_json::json!({"config": {"model": "m"}})));
        assert_eq!(with_settings.settings().unwrap()["config"]["model"], "m");
    }
}
