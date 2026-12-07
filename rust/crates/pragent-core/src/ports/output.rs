//! Where a command's rendered result goes.
//!
//! Python lets a command call the provider directly and lets the CLI print to stdout or write an
//! artifact file. The port separates the two: a command renders an [`Artifact`], and the entry
//! point chooses a sink (provider comment, stdout, file, JSON output).

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::Result;

/// What kind of result an artifact carries, mirroring the CLI's `--json-output` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    /// `/review` output.
    Review,
    /// `/describe` output.
    Description,
    /// `/ask` output.
    Answer,
    /// `/generate_labels` output.
    Labels,
    /// `/update_changelog` output.
    Changelog,
    /// `/help` output.
    Help,
    /// `/config` output.
    Config,
    /// Progress or failure notice shown while a command runs.
    Status,
}

/// One rendered result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Artifact {
    /// What the artifact is.
    pub kind: ArtifactKind,
    /// Stable identifier, used to update the same artifact across runs.
    pub id: String,
    /// Rendered body, byte-identical to what Python would publish.
    pub body: String,
    /// Structured data backing the body, when the command produced one.
    pub data: Option<Value>,
}

impl Artifact {
    /// A text artifact.
    pub fn new(kind: ArtifactKind, id: impl Into<String>, body: impl Into<String>) -> Self {
        Self {
            kind,
            id: id.into(),
            body: body.into(),
            data: None,
        }
    }

    /// Attach the structured data the body was rendered from.
    #[must_use]
    pub fn with_data(mut self, data: Value) -> Self {
        self.data = Some(data);
        self
    }
}

/// A destination for rendered artifacts.
#[async_trait]
pub trait OutputSink: Send + Sync {
    /// Deliver one artifact.
    async fn emit(&self, artifact: Artifact) -> Result<()>;
}
