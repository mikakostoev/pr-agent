//! Shared vocabulary for the Rust PR-Agent port.
//!
//! Everything that has to cross a crate boundary lives here: the diff and commit types,
//! the capability vocabulary, the error shapes, the model-call data types and the port
//! traits that providers, model handlers and commands implement independently.
//!
//! The port follows `pr_agent/` at the repository root. When a shape here disagrees with the
//! Python source, the Python source wins and this file is the bug.

#![cfg_attr(test, allow(clippy::unwrap_used))]

pub mod capability;
pub mod context;
pub mod error;
pub mod llm;
pub mod ports;
pub mod types;

pub use capability::{Capabilities, Capability};
pub use error::{IncompleteFilesError, PragentError, ProviderError, ProviderErrorKind, Result};
pub use types::{CodeSuggestionThread, EditType, FileContentSnapshot, FilePatchInfo, IncrementalPr, PrCommit};
