//! The metrics facade, matching `pr_agent/telemetry/meter.py`.
//!
//! Python creates three counters through the OpenTelemetry meter: `pr_agent.commands`,
//! `pr_agent.ai_calls` and `pr_agent.tokens`. When telemetry is disabled the meter is a no-op and
//! the counters still accept `add()`. This crate keeps that shape — the same three counters, the
//! same units, labels and zero-skipping rules — but stores them in-process, so a command records
//! a metric without an exporter, a collector or an async runtime. An exporter reads
//! [`Metrics::snapshot`] and is plugged in by wave 2; no Prometheus scrape server exists in this
//! wave, and Prometheus is deliberately absent rather than half-built.
//!
//! Label cardinality follows the Python comments: the repository and pull request are never
//! labels, because they are unbounded.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

/// The command counter, `pr_agent.commands`.
pub const COMMANDS_COUNTER: &str = "pr_agent.commands";
/// The AI-call counter, `pr_agent.ai_calls`.
pub const AI_CALLS_COUNTER: &str = "pr_agent.ai_calls";
/// The token counter, `pr_agent.tokens`.
pub const TOKENS_COUNTER: &str = "pr_agent.tokens";

/// Which counter a data point belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CounterName {
    /// Commands executed.
    Commands,
    /// Successful AI calls made.
    AiCalls,
    /// Tokens consumed.
    Tokens,
}

impl CounterName {
    /// The OpenTelemetry instrument name Python uses.
    #[must_use]
    pub fn instrument(self) -> &'static str {
        match self {
            CounterName::Commands => COMMANDS_COUNTER,
            CounterName::AiCalls => AI_CALLS_COUNTER,
            CounterName::Tokens => TOKENS_COUNTER,
        }
    }

    /// The unit, as Python declares it (`create_counter(..., unit=...)`).
    #[must_use]
    pub fn unit(self) -> &'static str {
        match self {
            CounterName::Commands => "{command}",
            CounterName::AiCalls => "{call}",
            CounterName::Tokens => "{token}",
        }
    }

    /// The description Python attaches to the counter.
    #[must_use]
    pub fn description(self) -> &'static str {
        match self {
            CounterName::Commands => "PR-Agent commands executed",
            CounterName::AiCalls => "Successful AI calls made by PR-Agent commands",
            CounterName::Tokens => "Tokens consumed by PR-Agent commands, by token type",
        }
    }

    /// Every counter, in the order Python creates them.
    #[must_use]
    pub fn all() -> [CounterName; 3] {
        [CounterName::Commands, CounterName::AiCalls, CounterName::Tokens]
    }
}

/// The `gen_ai.token.type` values Python reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TokenType {
    /// Prompt tokens.
    Input,
    /// Completion tokens.
    Output,
    /// Prompt tokens served from the provider's cache.
    CacheRead,
    /// Tokens written into the provider's cache.
    CacheCreation,
}

impl TokenType {
    /// The label value, matching `pr_agent/agent/pr_agent.py`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            TokenType::Input => "input",
            TokenType::Output => "output",
            TokenType::CacheRead => "cache_read",
            TokenType::CacheCreation => "cache_creation",
        }
    }
}

/// A metric's label set: `pr_agent.command`, `vcs.provider.name`, `pr_agent.fallback_used` and
/// `gen_ai.token.type`.
///
/// Kept sorted, so two label sets built in a different order are the same key and a snapshot is
/// deterministic.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Labels(Vec<(String, String)>);

impl Labels {
    /// An empty label set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The label set for a command run against a provider, matching the Python `labels` dict.
    ///
    /// `provider` is present because Python always supplies `vcs.provider.name`, including the
    /// literal `plain_diff` and `local` provider names.
    #[must_use]
    pub fn command(action: &str, provider: &str) -> Self {
        Self::new()
            .with("pr_agent.command", action)
            .with("vcs.provider.name", provider)
    }

    /// Add the fallback flag the token and AI-call counters carry.
    #[must_use]
    pub fn with_fallback_used(mut self, fallback_used: bool) -> Self {
        self.set("pr_agent.fallback_used", if fallback_used { "true" } else { "false" });
        self
    }

    /// Add the token type the token counter carries.
    #[must_use]
    pub fn with_token_type(mut self, token_type: TokenType) -> Self {
        self.set("gen_ai.token.type", token_type.as_str());
        self
    }

    /// Add one label, replacing a previous value for the same name.
    #[must_use]
    pub fn with(mut self, name: &str, value: &str) -> Self {
        self.set(name, value);
        self
    }

    fn set(&mut self, name: &str, value: &str) {
        self.0.retain(|(existing, _)| existing != name);
        self.0.push((name.to_string(), value.to_string()));
        self.0.sort();
    }

    /// The labels, sorted by name.
    #[must_use]
    pub fn as_pairs(&self) -> &[(String, String)] {
        &self.0
    }
}

/// One counter: a map of label set to accumulated value.
///
/// Cheap to clone and shared between the handles a command holds, so a `/review` that records a
/// command, three AI calls and four token types writes into one map.
#[derive(Debug, Clone, Default)]
pub struct Counter {
    points: Arc<Mutex<BTreeMap<Labels, u64>>>,
}

impl Counter {
    /// Record `value` for `labels`.
    ///
    /// A zero value is skipped, matching Python: a provider that reports no usage adds nothing.
    pub fn add(&self, value: u64, labels: &Labels) {
        if value == 0 {
            return;
        }
        let mut points = lock(&self.points);
        *points.entry(labels.clone()).or_insert(0) += value;
    }

    /// The total across every label set.
    #[must_use]
    pub fn total(&self) -> u64 {
        lock(&self.points).values().sum()
    }

    /// Every data point, sorted by label set.
    #[must_use]
    pub fn snapshot(&self) -> BTreeMap<Labels, u64> {
        lock(&self.points).clone()
    }
}

/// A poisoned lock still holds a usable map, and metrics must never fail a command.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The three counters Python creates, and the process-wide handle to them.
#[derive(Debug, Clone, Default)]
pub struct Metrics {
    inner: Arc<Counters>,
}

#[derive(Debug, Default)]
struct Counters {
    commands: Counter,
    ai_calls: Counter,
    tokens: Counter,
}

impl Metrics {
    /// A fresh, empty facade.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The process-wide facade.
    ///
    /// Python caches each counter with `lru_cache(maxsize=1)`; a single facade has the same
    /// effect and lets a test compare against the counters a command touched.
    #[must_use]
    pub fn global() -> &'static Metrics {
        static GLOBAL: std::sync::OnceLock<Metrics> = std::sync::OnceLock::new();
        GLOBAL.get_or_init(Self::new)
    }

    /// The commands counter.
    #[must_use]
    pub fn commands(&self) -> &Counter {
        &self.inner.commands
    }

    /// The AI-calls counter.
    #[must_use]
    pub fn ai_calls(&self) -> &Counter {
        &self.inner.ai_calls
    }

    /// The tokens counter.
    #[must_use]
    pub fn tokens(&self) -> &Counter {
        &self.inner.tokens
    }

    /// Record one executed command, as `get_commands_counter().add(1, labels)` does.
    pub fn record_command(&self, action: &str, provider: &str) {
        self.commands().add(1, &Labels::command(action, provider));
    }

    /// Record successful AI calls, as `get_ai_calls_counter().add(details.num_ai_calls, labels)`.
    pub fn record_ai_calls(&self, action: &str, provider: &str, fallback_used: bool, calls: u64) {
        let labels = Labels::command(action, provider).with_fallback_used(fallback_used);
        self.ai_calls().add(calls, &labels);
    }

    /// Record tokens of one type, as `get_tokens_counter().add(count, labels)`.
    pub fn record_tokens(&self, action: &str, provider: &str, fallback_used: bool, token_type: TokenType, count: u64) {
        let labels = Labels::command(action, provider)
            .with_fallback_used(fallback_used)
            .with_token_type(token_type);
        self.tokens().add(count, &labels);
    }

    /// Record every non-zero token count of a model call.
    pub fn record_token_usage(&self, action: &str, provider: &str, fallback_used: bool, usage: TokenUsage) {
        for (token_type, count) in usage.points() {
            self.record_tokens(action, provider, fallback_used, token_type, count);
        }
    }

    /// Every data point of one counter, for an exporter or a test.
    #[must_use]
    pub fn counter(&self, name: CounterName) -> Counter {
        match name {
            CounterName::Commands => self.commands().clone(),
            CounterName::AiCalls => self.ai_calls().clone(),
            CounterName::Tokens => self.tokens().clone(),
        }
    }

    /// The whole facade as data, which is what an exporter walks.
    #[must_use]
    pub fn snapshot(&self) -> MetricsSnapshot {
        MetricsSnapshot {
            counters: CounterName::all()
                .into_iter()
                .map(|name| (name, self.counter(name).snapshot()))
                .collect(),
        }
    }
}

/// Token counts for one model call, mirroring the `RunDetails` fields Python exports.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenUsage {
    /// Prompt tokens.
    pub prompt: u64,
    /// Completion tokens.
    pub completion: u64,
    /// Prompt tokens served from the provider cache.
    pub cache_read: u64,
    /// Tokens written into the provider cache.
    pub cache_creation: u64,
}

impl TokenUsage {
    /// The non-zero counts with their token type, in the order Python reports them.
    #[must_use]
    pub fn points(&self) -> Vec<(TokenType, u64)> {
        [
            (TokenType::Input, self.prompt),
            (TokenType::Output, self.completion),
            (TokenType::CacheRead, self.cache_read),
            (TokenType::CacheCreation, self.cache_creation),
        ]
        .into_iter()
        .filter(|(_, count)| *count > 0)
        .collect()
    }
}

/// A counter's data points, in label order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MetricsSnapshot {
    counters: BTreeMap<CounterName, BTreeMap<Labels, u64>>,
}

impl MetricsSnapshot {
    /// Whether nothing has been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.counters.values().all(BTreeMap::is_empty)
    }

    /// One counter's data points.
    #[must_use]
    pub fn counter(&self, name: CounterName) -> &BTreeMap<Labels, u64> {
        static EMPTY: std::sync::OnceLock<BTreeMap<Labels, u64>> = std::sync::OnceLock::new();
        self.counters
            .get(&name)
            .unwrap_or_else(|| EMPTY.get_or_init(BTreeMap::new))
    }

    /// Every counter, in [`CounterName::all`] order.
    #[must_use]
    pub fn counters(&self) -> &BTreeMap<CounterName, BTreeMap<Labels, u64>> {
        &self.counters
    }

    /// The total recorded for one counter.
    #[must_use]
    pub fn total(&self, name: CounterName) -> u64 {
        self.counter(name).values().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_carry_the_python_instrument_metadata() {
        assert_eq!(CounterName::Commands.instrument(), "pr_agent.commands");
        assert_eq!(CounterName::Tokens.unit(), "{token}");
        assert_eq!(
            CounterName::AiCalls.description(),
            "Successful AI calls made by PR-Agent commands"
        );
        assert_eq!(CounterName::all().len(), 3);
    }

    #[test]
    fn a_command_records_one_point_with_its_labels() {
        let metrics = Metrics::new();
        metrics.record_command("review", "github");
        metrics.record_command("review", "github");
        let points = metrics.commands().snapshot();
        assert_eq!(points.len(), 1);
        let (labels, value) = points.iter().next().expect("one point");
        assert_eq!(*value, 2);
        assert_eq!(
            labels.as_pairs(),
            &[
                ("pr_agent.command".to_string(), "review".to_string()),
                ("vcs.provider.name".to_string(), "github".to_string()),
            ]
        );
    }

    #[test]
    fn label_order_does_not_create_a_second_point() {
        let first = Labels::command("review", "github").with_token_type(TokenType::Input);
        let second = Labels::new()
            .with_token_type(TokenType::Input)
            .with("vcs.provider.name", "github")
            .with("pr_agent.command", "review");
        assert_eq!(first, second);
    }

    #[test]
    fn zero_values_are_skipped() {
        let metrics = Metrics::new();
        metrics.record_ai_calls("review", "github", false, 0);
        metrics.record_tokens("review", "github", false, TokenType::Input, 0);
        assert!(metrics.snapshot().is_empty());
    }

    #[test]
    fn tokens_are_split_by_type_and_fallback_flag() {
        let metrics = Metrics::new();
        metrics.record_token_usage(
            "review",
            "github",
            false,
            TokenUsage {
                prompt: 10,
                completion: 5,
                cache_read: 0,
                cache_creation: 2,
            },
        );
        metrics.record_tokens("review", "github", true, TokenType::Input, 1);
        let tokens = metrics.tokens().snapshot();
        assert_eq!(tokens.len(), 4, "three token types, then a fallback run");
        assert_eq!(metrics.snapshot().total(CounterName::Tokens), 18);
        assert_eq!(metrics.snapshot().total(CounterName::AiCalls), 0);
    }

    #[test]
    fn the_global_facade_is_shared() {
        let first = Metrics::global();
        let second = Metrics::global();
        assert!(std::ptr::eq(first, second));
    }

    #[test]
    fn a_poisoned_lock_does_not_fail_a_command() {
        let counter = Counter::default();
        let clone = counter.clone();
        let _ = std::thread::spawn(move || {
            let _guard = clone.points.lock().expect("first lock");
            panic!("poison the mutex");
        })
        .join();
        counter.add(1, &Labels::command("review", "github"));
        assert_eq!(counter.total(), 1);
    }
}
