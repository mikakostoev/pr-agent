//! Prompt rendering, token counting and model-output repair for the Rust PR-Agent.
//!
//! The four concerns here are the ones `pr_agent/algo/token_handler.py`, `token_budget.py`,
//! `utils.py` (the YAML half) and `code_fence.py` provide, split so a command can use one of them
//! without the others:
//!
//! | Module | Python counterpart |
//! |---|---|
//! | [`render`] | `TokenHandler._get_system_user_tokens`, `AttemptTokenBudget.render_prompt_templates`, `instruction_context` |
//! | [`tokens`] | `TokenEncoder`, `TokenHandler.count_tokens` |
//! | [`budget`] | `token_budget.py` (the parts `review`/`describe` call) |
//! | [`yaml`] | `load_yaml`, `try_fix_yaml` and their fallbacks |
//! | [`markdown`] | `_get_fence`, `get_suggestion_fence`, `replace_code_tags`, `strip_wrapping_code_fence` |
//!
//! Nothing here holds prompt text: templates are data, read from `PR_AGENT_DATA_DIR` (or
//! `pr_agent/settings/` as the fallback) by the configuration crate and handed to [`render`] as
//! strings.

pub mod budget;
pub mod markdown;
pub mod render;
pub mod tokens;
pub mod yaml;

pub use budget::{
    AttemptTokenBudget, BudgetError, BudgetErrorKind, BudgetSettings, DEFAULT_TRUNCATION_MARKER, FitOptions,
    FittedPrompt, InputCeilingOptions, TextRetention, get_max_input_tokens,
};
pub use markdown::{get_fence, get_suggestion_fence, replace_code_tags, strip_wrapping_code_fence};
pub use render::{PromptRenderer, RenderedPrompt, append_protected_system_instructions};
pub use tokens::{TokenCounter, count_tokens, encoder_for_model, patch_tokens};
pub use yaml::{
    LoadYamlOptions, TryFixYamlOptions, YamlError, drop_sign_off_after_wrapper_fence, load_yaml, load_yaml_with,
    sanitize_yaml_control_chars, try_fix_yaml, try_fix_yaml_with,
};
