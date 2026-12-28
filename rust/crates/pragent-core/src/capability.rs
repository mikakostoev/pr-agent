//! The capability vocabulary behind Python's `is_supported("<name>")`.
//!
//! Python providers answer `True` for every capability unless their own `is_supported`
//! refuses it, so this crate models the *refused* set instead of an allowed set. That keeps
//! the port additive: a provider that does not list a capability supports it, exactly as in
//! `pr_agent/git_providers/*.py`.

use std::{collections::HashSet, fmt, str::FromStr};

use serde::{Deserialize, Serialize};

/// One capability a provider can support or refuse.
///
/// The known set is the complete vocabulary found in the Python tree. `Other` exists because
/// host configuration and provider plugins can pass names the port has never seen, and Python
/// tolerates those (it returns `True` for them).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "String", into = "String")]
pub enum Capability {
    /// Provider can push code to the pull request branch.
    PushCode,
    /// Provider renders GitHub-flavoured Markdown.
    GfmMarkdown,
    /// Provider can read issue comments.
    GetIssueComments,
    /// Provider can read and publish labels.
    GetLabels,
    /// Provider can edit an existing comment.
    EditComment,
    /// Provider can delete a comment.
    RemoveComment,
    /// Provider escapes backslashes in Markdown.
    MarkdownBackslashEscapes,
    /// Provider can report the CI status of the head commit.
    HeadCiStatus,
    /// Provider can tell whether the head is stale against the base branch.
    HeadStaleness,
    /// Provider can verify that every author in the pull request is human.
    AuthorHumanCheck,
    /// A name the port does not model; treated like Python's permissive default.
    Other(String),
}

impl Capability {
    /// The wire name, matching the Python string exactly.
    pub fn as_str(&self) -> &str {
        match self {
            Self::PushCode => "push_code",
            Self::GfmMarkdown => "gfm_markdown",
            Self::GetIssueComments => "get_issue_comments",
            Self::GetLabels => "get_labels",
            Self::EditComment => "edit_comment",
            Self::RemoveComment => "remove_comment",
            Self::MarkdownBackslashEscapes => "markdown_backslash_escapes",
            Self::HeadCiStatus => "head_ci_status",
            Self::HeadStaleness => "head_staleness",
            Self::AuthorHumanCheck => "author_human_check",
            Self::Other(name) => name,
        }
    }

    /// Every modelled capability, in the order the Python providers list them.
    pub fn known() -> Vec<Self> {
        vec![
            Self::PushCode,
            Self::GfmMarkdown,
            Self::GetIssueComments,
            Self::GetLabels,
            Self::EditComment,
            Self::RemoveComment,
            Self::MarkdownBackslashEscapes,
            Self::HeadCiStatus,
            Self::HeadStaleness,
            Self::AuthorHumanCheck,
        ]
    }

    /// Whether this is a name the port models, as opposed to [`Capability::Other`].
    pub fn is_known(&self) -> bool {
        !matches!(self, Self::Other(_))
    }
}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Capability {
    /// Never fails: an unknown name becomes [`Capability::Other`] so a host setting cannot
    /// break dispatch the way a hard error would.
    type Err = std::convert::Infallible;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let known = match value {
            "push_code" => Self::PushCode,
            "gfm_markdown" => Self::GfmMarkdown,
            "get_issue_comments" => Self::GetIssueComments,
            "get_labels" => Self::GetLabels,
            "edit_comment" => Self::EditComment,
            "remove_comment" => Self::RemoveComment,
            "markdown_backslash_escapes" => Self::MarkdownBackslashEscapes,
            "head_ci_status" => Self::HeadCiStatus,
            "head_staleness" => Self::HeadStaleness,
            "author_human_check" => Self::AuthorHumanCheck,
            other => return Ok(Self::Other(other.to_owned())),
        };
        Ok(known)
    }
}

impl From<&str> for Capability {
    fn from(value: &str) -> Self {
        // `Infallible` makes this conversion total.
        value.parse().unwrap_or_else(|never| match never {})
    }
}

impl From<String> for Capability {
    fn from(value: String) -> Self {
        Self::from(value.as_str())
    }
}

impl From<Capability> for String {
    fn from(value: Capability) -> Self {
        value.as_str().to_owned()
    }
}

/// The capabilities a provider refuses, mirroring Python's per-provider `is_supported`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Capabilities {
    refused: HashSet<Capability>,
}

impl Capabilities {
    /// A provider that refuses nothing, which is Python's default `is_supported`.
    pub fn permissive() -> Self {
        Self::default()
    }

    /// A provider that refuses the named capabilities.
    pub fn refusing(capabilities: impl IntoIterator<Item = Capability>) -> Self {
        Self {
            refused: capabilities.into_iter().collect(),
        }
    }

    /// Add one refused capability.
    pub fn refuse(&mut self, capability: Capability) {
        self.refused.insert(capability);
    }

    /// Whether the provider refuses this capability.
    pub fn refuses(&self, capability: &Capability) -> bool {
        self.refused.contains(capability)
    }

    /// Whether the provider supports this capability.
    pub fn supports(&self, capability: &Capability) -> bool {
        !self.refuses(capability)
    }

    /// The refused capabilities, for logging and parity assertions.
    pub fn refused_capabilities(&self) -> impl Iterator<Item = &Capability> {
        self.refused.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_names_round_trip() {
        for capability in Capability::known() {
            let parsed: Capability = capability.as_str().parse().unwrap();
            assert_eq!(parsed, capability);
            assert!(parsed.is_known());
        }
    }

    #[test]
    fn unknown_names_are_tolerated() {
        let parsed: Capability = "some_future_capability".parse().unwrap();
        assert_eq!(parsed, Capability::Other("some_future_capability".to_owned()));
        assert!(!parsed.is_known());
    }

    #[test]
    fn permissive_provider_supports_everything() {
        let capabilities = Capabilities::permissive();
        for capability in Capability::known() {
            assert!(capabilities.supports(&capability));
        }
    }

    #[test]
    fn refusing_provider_matches_python_lists() {
        // Mirrors `plain_diff_provider.is_supported`.
        let capabilities = Capabilities::refusing([
            Capability::GetIssueComments,
            Capability::GetLabels,
            Capability::EditComment,
            Capability::RemoveComment,
            Capability::HeadCiStatus,
            Capability::HeadStaleness,
            Capability::AuthorHumanCheck,
        ]);
        assert!(!capabilities.supports(&Capability::GetIssueComments));
        assert!(capabilities.supports(&Capability::GfmMarkdown));
        assert!(capabilities.supports(&Capability::PushCode));
    }

    #[test]
    fn serde_uses_wire_names() {
        let json = serde_json::to_string(&Capability::GfmMarkdown).unwrap();
        assert_eq!(json, "\"gfm_markdown\"");
        let parsed: Capability = serde_json::from_str("\"markdown_backslash_escapes\"").unwrap();
        assert_eq!(parsed, Capability::MarkdownBackslashEscapes);
    }
}
