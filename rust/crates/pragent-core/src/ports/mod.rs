//! Port traits implemented by independent crates.
//!
//! A wave-1 provider (`pragent-git`), model handler (`pragent-llm`) and a wave-2 command
//! (`pragent-commands`) can be written at the same time because all three compile against these
//! definitions and none of them imports a peer crate.
//!
//! Adding a *required* method is a shared change: post it on the board and let the
//! `pragent-core` owner land it. Adding a method with a default implementation is free.

pub mod ai;
pub mod git;
pub mod output;
pub mod settings;

pub use ai::AiHandler;
pub use git::{
    CommentId, CommentOptions, GitProvider, InlineComment, IssueComment, PersistentCommentOptions, Reaction, ReactionId,
};
pub use output::{Artifact, ArtifactKind, OutputSink};
pub use settings::SettingsView;
