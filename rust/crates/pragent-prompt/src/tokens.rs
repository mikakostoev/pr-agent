//! Token counting, ported from `TokenEncoder` in `pr_agent/algo/token_handler.py`.
//!
//! Python resolves an encoding per model and keeps the last one for the configured model plus a
//! fresh lookup for an explicit fallback model. The port keeps a cache keyed by model instead,
//! which is the same observation with the race removed: the encoder for a model never changes,
//! so a `RwLock<HashMap<..>>` hands out `Arc<CoreBPE>` clones and two concurrent requests for
//! different models cannot observe each other's tokenizer.
//!
//! Counting is the encoder estimate (`len(encoder.encode(text, disallowed_special=()))`), which
//! is what `TokenHandler.count_tokens` returns unless `force_accurate` is passed. The accurate
//! path calls LiteLLM's provider counter and belongs to `pragent-llm`.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use pragent_core::{PragentError, Result};
use tiktoken_rs::{CoreBPE, get_bpe_from_model, o200k_base};

/// Python's fallback encoding for every model it cannot resolve.
const FALLBACK_ENCODING: &str = "o200k_base";

fn cache() -> &'static RwLock<HashMap<String, Arc<CoreBPE>>> {
    static CACHE: OnceLock<RwLock<HashMap<String, Arc<CoreBPE>>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

/// The encoder for `model`, mirroring `TokenEncoder.get_token_encoder`.
///
/// `gpt*` models are looked up by name the way Python's `encoding_for_model` does; everything
/// else, and every model that lookup rejects, uses `o200k_base`. A poisoned cache lock is
/// recovered rather than propagated: the cache holds no invariants a panic could break.
pub fn encoder_for_model(model: &str) -> Arc<CoreBPE> {
    if let Some(encoder) = read_cache(model) {
        return encoder;
    }
    // Insert under the write lock and return the *stored* encoder, so two threads that both
    // missed the cache hand out the same instance instead of each keeping its own.
    let mut cache = match cache().write() {
        Ok(cache) => cache,
        Err(poisoned) => poisoned.into_inner(),
    };
    Arc::clone(
        cache
            .entry(model.to_string())
            .or_insert_with(|| Arc::new(resolve_encoder(model))),
    )
}

fn read_cache(model: &str) -> Option<Arc<CoreBPE>> {
    match cache().read() {
        Ok(cache) => cache.get(model).cloned(),
        Err(poisoned) => poisoned.into_inner().get(model).cloned(),
    }
}

fn resolve_encoder(model: &str) -> CoreBPE {
    if model.contains("gpt")
        && let Ok(encoder) = get_bpe_from_model(model)
    {
        return encoder;
    }
    o200k_base().unwrap_or_else(|error| {
        // The encoding table is compiled in, so this cannot fail in a shipped build; a build that
        // manages it fails loudly instead of returning a zero-token encoder.
        panic!("the compiled-in {FALLBACK_ENCODING} table is unusable: {error}")
    })
}

/// Count the tokens of `text` for `model`, mirroring `count_tokens(text)` without
/// `force_accurate`.
pub fn count_tokens(model: &str, text: &str) -> usize {
    encoder_for_model(model).encode_ordinary(text).len()
}

/// Count the tokens of `text` with an encoder the caller already resolved.
pub fn count_tokens_with(encoder: &CoreBPE, text: &str) -> usize {
    encoder.encode_ordinary(text).len()
}

/// Decode token ids, dropping a partial multi-byte character the way Python's
/// `decode(errors="ignore")` does.
///
/// `keep_tail` decides which end loses the dangling character: a prefix cut leaves it at the end
/// of the slice, a suffix cut leaves it at the start.
#[must_use]
pub fn decode_lossy(encoder: &CoreBPE, tokens: &[tiktoken_rs::Rank], keep_tail: bool) -> String {
    let mut retained = tokens.to_vec();
    loop {
        match encoder.decode(retained.clone()) {
            Ok(text) => return text,
            Err(_) if !retained.is_empty() => {
                if keep_tail {
                    retained.remove(0);
                } else {
                    retained.pop();
                }
            }
            Err(_) => return String::new(),
        }
    }
}

/// The token count Python stores in `FilePatchInfo.tokens`: the encoder estimate of the file's
/// patch under the configured model, with `-1` meaning "not computed yet".
pub fn patch_tokens(model: &str, patch: &str) -> i64 {
    i64::try_from(count_tokens(model, patch)).unwrap_or(i64::MAX)
}

/// A counter bound to one model, the shape `TokenHandler` hands to commands.
#[derive(Clone)]
pub struct TokenCounter {
    model: String,
    encoder: Arc<CoreBPE>,
}

impl std::fmt::Debug for TokenCounter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TokenCounter")
            .field("model", &self.model)
            .finish()
    }
}

impl TokenCounter {
    /// Bind a counter to `model`, resolving (and caching) its encoder once.
    pub fn new(model: impl Into<String>) -> Self {
        let model = model.into();
        let encoder = encoder_for_model(&model);
        Self { model, encoder }
    }

    /// The model this counter resolves tokens for.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Rebinding to another model, as `TokenHandler.for_model` does for a fallback attempt.
    #[must_use]
    pub fn for_model(&self, model: &str) -> Self {
        if model == self.model {
            return self.clone();
        }
        Self::new(model)
    }

    /// The encoder this counter resolved, for callers that need decode as well as count.
    #[must_use]
    pub fn encoder(&self) -> &CoreBPE {
        &self.encoder
    }

    /// Encoder estimate for `text`.
    #[must_use]
    pub fn count(&self, text: &str) -> usize {
        count_tokens_with(&self.encoder, text)
    }

    /// Sum of the encoder estimates of every message, for a cheap pre-flight budget.
    #[must_use]
    pub fn count_all<'a>(&self, texts: impl IntoIterator<Item = &'a str>) -> usize {
        texts.into_iter().map(|text| self.count(text)).sum()
    }

    /// Fail loudly if a model resolves to no encoder at all.
    ///
    /// Counting itself cannot fail, so this exists for callers that want the `Result` shape of
    /// the surrounding budget code.
    pub fn validate(&self) -> Result<()> {
        if self.encoder.encode_ordinary("").is_empty() {
            return Err(PragentError::Token(format!("no tokenizer for model '{}'", self.model)));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt_models_use_the_openai_encoding() {
        // o200k_base splits this sentence into the same 10 tokens Python records.
        assert_eq!(
            count_tokens("gpt-4o-mini", "The quick brown fox jumps over the lazy dog."),
            10
        );
    }

    #[test]
    fn unknown_models_fall_back_to_o200k_base() {
        assert_eq!(count_tokens("claude-3-5-sonnet", "The quick brown fox"), 4);
    }

    #[test]
    fn encoder_cache_is_shared_across_threads() {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                std::thread::spawn(|| {
                    let first = encoder_for_model("gpt-4o-mini");
                    let second = encoder_for_model("gpt-4o-mini");
                    assert!(Arc::ptr_eq(&first, &second));
                    first.encode_ordinary("hello").len()
                })
            })
            .collect();
        for handle in handles {
            assert_eq!(handle.join().expect("thread finishes"), 1);
        }
    }

    #[test]
    fn counter_rebinds_without_mutating_the_original() {
        let counter = TokenCounter::new("gpt-4o-mini");
        let other = counter.for_model("claude-3-5-sonnet");
        assert_eq!(counter.model(), "gpt-4o-mini");
        assert_eq!(other.model(), "claude-3-5-sonnet");
    }
}
