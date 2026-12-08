//! Hidden comment identities and the persistent-comment formatting they drive.
//!
//! Ported from `pr_agent/algo/comment_identity.py`. An identity is an HTML comment a published
//! comment carries so the next run finds it again; `_ALL_COMMENT_IDENTITIES` is the set that
//! marks a comment as *somebody else's* artifact, which is what stops one command from
//! overwriting another command's comment.

/// `PRReviewHeader`.
pub const PR_REVIEW_HEADER_REGULAR: &str = "## PR Reviewer Guide";
/// `PRReviewHeader.INCREMENTAL`.
pub const PR_REVIEW_HEADER_INCREMENTAL: &str = "## Incremental PR Reviewer Guide";
/// `PRReviewIdentity.REGULAR`.
pub const PR_REVIEW_IDENTITY_REGULAR: &str = "<!-- pr-agent:review:full -->";
/// `PRReviewIdentity.INCREMENTAL`.
pub const PR_REVIEW_IDENTITY_INCREMENTAL: &str = "<!-- pr-agent:review:incremental -->";
/// `PRCommandNoticeIdentity::INCOMPLETE_GITHUB_FILES`, the marker of the notice published when
/// GitHub's changed-file set cannot be trusted (`git_provider.py:137`).
pub const INCOMPLETE_GITHUB_FILES_MARKER: &str = "<!-- pr-agent:github-incomplete-files -->";

/// `_ALL_COMMENT_IDENTITIES`, in Python's order.
pub const ALL_COMMENT_IDENTITIES: [&str; 11] = [
    "<!-- pr-agent:review:full -->",
    "<!-- pr-agent:review:incremental -->",
    "<!-- pr-agent:improve:summary -->",
    "<!-- pr-agent:improve:no-suggestions -->",
    "<!-- pr-agent:improve:unanchored -->",
    "<!-- pr-agent:bitbucket-incomplete-files -->",
    "<!-- pr-agent:review:commits -->",
    "<!-- pr-agent:unchanged-diff -->",
    "<!-- pr-agent:review:failure -->",
    "<!-- pr-agent:describe:persistent -->",
    "<!-- pr-agent:review:auto-approval -->",
];

/// `_REVIEW_IDENTITY_HEADER_LINES`: identities only count near the top of a comment.
const REVIEW_IDENTITY_HEADER_LINES: usize = 5;

/// Both stored forms of a known identity: the HTML comment and the link-reference form a
/// provider that escapes HTML comments would store (`hidden_marker_forms`).
pub fn hidden_marker_forms(identity: &str) -> Vec<String> {
    for marker in ALL_COMMENT_IDENTITIES {
        let reference = format!(
            "[{}]: https://github.com/The-PR-Agent/pr-agent",
            &marker[5..marker.len() - 4]
        );
        if identity == marker || identity == reference {
            return vec![marker.to_owned(), reference];
        }
    }
    vec![identity.to_owned()]
}

/// The form to write for a provider. Every provider in this crate keeps HTML comments, so the
/// identity itself is used; the link-reference form is only for providers that escape them.
pub fn render_hidden_marker(identity: &str) -> String {
    hidden_marker_forms(identity)
        .into_iter()
        .next()
        .unwrap_or_else(|| identity.to_owned())
}

/// Whether `body` already carries `identity` (`comment_matches_identity`).
pub fn comment_matches_identity(body: &str, identity: &str) -> bool {
    if body.is_empty() || identity.is_empty() {
        return false;
    }
    let forms = hidden_marker_forms(identity);
    if identity.starts_with("<!--") || forms.len() > 1 {
        return body
            .lines()
            .take(REVIEW_IDENTITY_HEADER_LINES)
            .any(|line| forms.iter().any(|form| line.trim() == form));
    }
    body.starts_with(identity)
}

/// Whether `body` carries a different known identity (`comment_carries_other_identity`).
pub fn comment_carries_other_identity(body: &str, identity_marker: Option<&str>) -> bool {
    let own_forms = identity_marker.map(hidden_marker_forms).unwrap_or_default();
    ALL_COMMENT_IDENTITIES
        .iter()
        .filter(|identity| !own_forms.iter().any(|form| form == *identity))
        .any(|identity| comment_matches_identity(body, identity))
}

/// Insert the hidden identity after the visible heading (`add_comment_identity`).
pub fn add_comment_identity(pr_comment: &str, identity_marker: Option<&str>) -> String {
    let Some(identity_marker) = identity_marker.filter(|marker| !marker.is_empty()) else {
        return pr_comment.to_owned();
    };
    if pr_comment.is_empty() || comment_matches_identity(pr_comment, identity_marker) {
        return pr_comment.to_owned();
    }
    let marker = render_hidden_marker(identity_marker);
    match pr_comment.split_once("\n\n") {
        None => format!("{}\n\n{marker}", pr_comment.trim_end()),
        Some((heading, remainder)) => format!("{heading}\n\n{marker}\n\n{remainder}"),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn identity_is_inserted_after_the_heading() {
        let body = "## Header\n\ncontent";
        assert_eq!(
            add_comment_identity(body, Some(PR_REVIEW_IDENTITY_REGULAR)),
            format!("## Header\n\n{PR_REVIEW_IDENTITY_REGULAR}\n\ncontent")
        );
    }

    #[test]
    fn a_single_paragraph_body_gets_the_marker_appended() {
        assert_eq!(
            add_comment_identity("only text", Some(PR_REVIEW_IDENTITY_REGULAR)),
            format!("only text\n\n{PR_REVIEW_IDENTITY_REGULAR}")
        );
    }

    #[test]
    fn an_existing_identity_is_not_duplicated() {
        let body = format!("## Header\n\n{PR_REVIEW_IDENTITY_REGULAR}\n\ncontent");
        assert_eq!(add_comment_identity(&body, Some(PR_REVIEW_IDENTITY_REGULAR)), body);
    }

    #[test]
    fn legacy_visible_header_matches_as_a_prefix() {
        assert!(comment_matches_identity(
            "## PR Reviewer Guide\n\nstuff",
            PR_REVIEW_HEADER_REGULAR
        ));
        assert!(!comment_matches_identity(
            "intro\n\n## PR Reviewer Guide",
            PR_REVIEW_HEADER_REGULAR
        ));
    }

    #[test]
    fn another_commands_identity_is_detected() {
        let body = "## PR Code Suggestions ✨\n<!-- pr-agent:improve:summary -->\nbody";
        assert!(comment_carries_other_identity(body, Some(PR_REVIEW_IDENTITY_REGULAR)));
        assert!(!comment_carries_other_identity(
            body,
            Some("<!-- pr-agent:improve:summary -->")
        ));
    }

    #[test]
    fn reference_form_is_recognised() {
        let reference = "[pr-agent:review:full]: https://github.com/The-PR-Agent/pr-agent";
        let body = format!("## Header\n\n{reference}\n\ncontent");
        assert!(comment_matches_identity(&body, PR_REVIEW_IDENTITY_REGULAR));
    }
}
