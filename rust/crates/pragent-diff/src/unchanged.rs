//! The `skip_unchanged_diff` records: hidden markers, fingerprinting and the skip decision.
//!
//! Port of the provider-independent half of `pr_agent/algo/unchanged_diff.py`. Each command keeps
//! its own record as a hidden marker inside one comment PR-Agent authored, and a run is skipped
//! when the head commit and target branch name are unchanged, or when the diff fingerprint is
//! unchanged: a rebase that changes no content moves the head but keeps the diff, and a CI re-run
//! after the target branch moved keeps the head but can shift the diff context.
//!
//! Publishing, reading the comment and `git_provider` interaction stay in the provider and
//! command layers; everything that decides *what to publish* and *whether to skip* is here, so
//! the marker text and the fingerprint are byte-identical to Python.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::LazyLock;

use pragent_core::FilePatchInfo;
use regex::Regex;
use sha2::{Digest, Sha256};

/// The hidden marker that identifies the comment holding the records.
pub const UNCHANGED_DIFF_IDENTITY: &str = "<!-- pr-agent:unchanged-diff -->";

/// The explanation published with the records.
const UNCHANGED_DIFF_EXPLANATION: &str = "`skip_unchanged_diff` is on: PR-Agent does not run an automatic \
`/review` or `/describe` again when the PR has not changed since that command last succeeded.";

/// `<!-- pr-agent:unchanged-diff:<tool> <hash> <head|-> <quoted branch> -->`
static RE_RECORD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\A<!-- pr-agent:unchanged-diff:([a-z_]+) ([0-9a-f]{64}) ([0-9a-f]{7,64}|-) (\S*) -->\z")
        .expect("the record marker pattern is a fixed literal")
});

/// `<!-- pr-agent:unchanged-diff-skipped:<tool> <commit|diff> -->`
static RE_SKIPPED: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\A<!-- pr-agent:unchanged-diff-skipped:([a-z_]+) (commit|diff) -->\z")
        .expect("the skip marker pattern is a fixed literal")
});

/// A hunk header whose line numbers are dropped before fingerprinting.
static RE_HUNK_LINE_NUMBERS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@").expect("the hunk header pattern is a fixed literal")
});

/// What a command recorded after its last successful run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunState {
    /// Fingerprint of the changed files.
    pub diff_hash: String,
    /// Head commit, or empty when the provider could not report one.
    pub head_sha: String,
    /// Target branch name, or empty when the provider could not report one.
    pub target_branch: String,
}

/// Why a command is skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipReason {
    /// The head commit and target branch name are unchanged.
    Commit,
    /// The diff fingerprint is unchanged.
    Diff,
}

impl SkipReason {
    /// The record value, as the marker stores it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Commit => "commit",
            Self::Diff => "diff",
        }
    }

    /// The stored value as a reason, or `None` for a value the port does not model.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "commit" => Some(Self::Commit),
            "diff" => Some(Self::Diff),
            _ => None,
        }
    }

    /// The sentence shown in the published notice.
    #[must_use]
    pub fn text(self) -> &'static str {
        match self {
            Self::Commit => "the head commit and target branch name have not changed since its last successful run",
            Self::Diff => "the diff has not changed since its last successful run",
        }
    }
}

/// Render the marker one command writes.
///
/// The branch name is percent-encoded, so a name such as `a-->b` cannot close the HTML comment
/// early.
#[must_use]
pub fn format_unchanged_diff_marker(tool: &str, state: &RunState) -> String {
    let head = if state.head_sha.is_empty() {
        "-"
    } else {
        state.head_sha.as_str()
    };
    format!(
        "<!-- pr-agent:unchanged-diff:{tool} {} {head} {} -->",
        state.diff_hash,
        quote_percent(&state.target_branch)
    )
}

/// Read the per-command records and skip notices out of a comment body.
#[must_use]
pub fn parse_unchanged_diff_comment(body: &str) -> (BTreeMap<String, RunState>, BTreeMap<String, String>) {
    let mut records = BTreeMap::new();
    let mut skipped = BTreeMap::new();
    let mut lines = body.split('\n');
    if lines.next() != Some(UNCHANGED_DIFF_IDENTITY) {
        return (records, skipped);
    }
    for line in lines {
        if let Some(captures) = RE_RECORD.captures(line) {
            let tool = captures.get(1).map_or("", |value| value.as_str());
            let diff_hash = captures.get(2).map_or("", |value| value.as_str());
            let head = captures.get(3).map_or("-", |value| value.as_str());
            let target = captures.get(4).map_or("", |value| value.as_str());
            records.insert(
                tool.to_owned(),
                RunState {
                    diff_hash: diff_hash.to_owned(),
                    head_sha: if head == "-" { String::new() } else { head.to_owned() },
                    target_branch: unquote_percent(target),
                },
            );
        } else if let Some(captures) = RE_SKIPPED.captures(line) {
            let tool = captures.get(1).map_or("", |value| value.as_str());
            let reason = captures.get(2).map_or("", |value| value.as_str());
            skipped.insert(tool.to_owned(), reason.to_owned());
        }
    }
    (records, skipped)
}

/// Render the whole comment: the records followed by one notice per skipped command.
#[must_use]
pub fn render_unchanged_diff_comment(
    records: &BTreeMap<String, RunState>,
    skipped: &BTreeMap<String, String>,
) -> String {
    let mut lines = vec![
        UNCHANGED_DIFF_IDENTITY.to_owned(),
        String::new(),
        UNCHANGED_DIFF_EXPLANATION.to_owned(),
        String::new(),
    ];
    for (tool, state) in records {
        lines.push(format_unchanged_diff_marker(tool, state));
    }
    for (tool, reason) in skipped {
        let Some(reason) = SkipReason::parse(reason) else {
            continue;
        };
        lines.push(String::new());
        lines.push(format!(
            "<!-- pr-agent:unchanged-diff-skipped:{tool} {} -->",
            reason.as_str()
        ));
        lines.push(format!(
            "**`/{tool}` skipped:** {}, so its earlier output was kept. Comment `/{tool}` to run it again.",
            reason.text()
        ));
    }
    lines.join("\n")
}

/// Decide whether a command can be skipped.
///
/// `diff_comparable` is `false` when a file has no patch, because a binary file or a file whose
/// content the provider could not read can change without changing the fingerprint.
#[must_use]
pub fn skip_reason(current: &RunState, stored: &RunState, diff_comparable: bool) -> Option<SkipReason> {
    if !current.head_sha.is_empty()
        && !current.target_branch.is_empty()
        && current.head_sha == stored.head_sha
        && current.target_branch == stored.target_branch
    {
        return Some(SkipReason::Commit);
    }
    if diff_comparable && current.diff_hash == stored.diff_hash {
        return Some(SkipReason::Diff);
    }
    None
}

/// `commit_patch_fingerprint`: one hash over the sorted `(name, patch)` pairs, with the hunk line
/// numbers dropped so a rebase that only moves them keeps the fingerprint.
#[must_use]
pub fn commit_patch_fingerprint(files: impl IntoIterator<Item = (String, String)>) -> String {
    let mut entries: Vec<(String, String)> = files
        .into_iter()
        .map(|(name, patch)| (name, RE_HUNK_LINE_NUMBERS.replace_all(&patch, "@@").into_owned()))
        .collect();
    entries.sort();
    let mut digest = Sha256::new();
    for (name, patch) in entries {
        digest.update(name.as_bytes());
        digest.update(b"\0");
        digest.update(patch.as_bytes());
        digest.update(b"\0");
    }
    hex(&digest.finalize())
}

/// The fingerprint of a changed-file list, as the unchanged-diff guard computes it.
#[must_use]
pub fn diff_fingerprint(files: &[FilePatchInfo]) -> String {
    commit_patch_fingerprint(files.iter().map(|file| {
        let name = format!(
            "{}\0{}",
            file.old_filename.as_deref().unwrap_or_default(),
            file.filename
        );
        (name, file.patch.clone())
    }))
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// `urllib.parse.quote(value, safe="")`: everything except unreserved characters is percent
/// encoded, byte by byte.
#[must_use]
pub fn quote_percent(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-' | b'~') {
            out.push(char::from(*byte));
        } else {
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

/// `urllib.parse.unquote`: decode the percent escapes and read the bytes as UTF-8.
#[must_use]
pub fn unquote_percent(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && let (Some(high), Some(low)) = (hex_value(bytes[index + 1]), hex_value(bytes[index + 2]))
        {
            decoded.push(high * 16 + low);
            index += 3;
            continue;
        }
        decoded.push(bytes[index]);
        index += 1;
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pragent_core::EditType;

    fn state() -> RunState {
        RunState {
            diff_hash: "a".repeat(64),
            head_sha: "1234567".to_owned(),
            target_branch: "main".to_owned(),
        }
    }

    #[test]
    fn a_marker_round_trips_through_the_parser() {
        let body = format!(
            "{UNCHANGED_DIFF_IDENTITY}\n\nprose\n\n{}",
            format_unchanged_diff_marker("review", &state())
        );
        let (records, skipped) = parse_unchanged_diff_comment(&body);
        assert_eq!(records.get("review"), Some(&state()));
        assert!(skipped.is_empty());
    }

    #[test]
    fn a_body_without_the_identity_has_no_records() {
        let body = format_unchanged_diff_marker("review", &state());
        let (records, skipped) = parse_unchanged_diff_comment(&body);
        assert!(records.is_empty());
        assert!(skipped.is_empty());
    }

    #[test]
    fn an_empty_head_round_trips_as_a_dash() {
        let mut state = state();
        state.head_sha = String::new();
        let marker = format_unchanged_diff_marker("describe", &state);
        assert!(marker.contains(" - "), "{marker}");
        let (records, _) = parse_unchanged_diff_comment(&format!("{UNCHANGED_DIFF_IDENTITY}\n{marker}"));
        assert_eq!(records.get("describe").map(|state| state.head_sha.as_str()), Some(""));
    }

    #[test]
    fn a_branch_name_cannot_close_the_comment() {
        let mut state = state();
        state.target_branch = "a-->b".to_owned();
        let marker = format_unchanged_diff_marker("review", &state);
        assert!(marker.contains("a--%3Eb"));
        let (records, _) = parse_unchanged_diff_comment(&format!("{UNCHANGED_DIFF_IDENTITY}\n{marker}"));
        assert_eq!(
            records.get("review").map(|state| state.target_branch.as_str()),
            Some("a-->b")
        );
    }

    #[test]
    fn percent_coding_matches_urllib() {
        assert_eq!(quote_percent("main"), "main");
        assert_eq!(quote_percent("feature/rust-diff"), "feature%2Frust-diff");
        assert_eq!(quote_percent("a b"), "a%20b");
        assert_eq!(quote_percent("é"), "%C3%A9");
        assert_eq!(unquote_percent("feature%2Frust-diff"), "feature/rust-diff");
        assert_eq!(unquote_percent("%C3%A9"), "é");
        // A stray percent sign is left alone, as urllib does.
        assert_eq!(unquote_percent("100%"), "100%");
    }

    #[test]
    fn a_record_marker_with_a_short_hash_is_not_a_record() {
        let body = format!("{UNCHANGED_DIFF_IDENTITY}\n<!-- pr-agent:unchanged-diff:review deadbeef 1234567 main -->");
        assert!(parse_unchanged_diff_comment(&body).0.is_empty());
    }

    #[test]
    fn the_comment_lists_records_and_skip_notices_in_order() {
        let mut records = BTreeMap::new();
        records.insert("review".to_owned(), state());
        records.insert("describe".to_owned(), state());
        let mut skipped = BTreeMap::new();
        skipped.insert("review".to_owned(), "commit".to_owned());
        skipped.insert("bogus".to_owned(), "not-a-reason".to_owned());
        let body = render_unchanged_diff_comment(&records, &skipped);
        assert!(body.starts_with(UNCHANGED_DIFF_IDENTITY));
        let review = body.find("unchanged-diff:describe").expect("describe is listed");
        let describe = body.find("unchanged-diff:review").expect("review is listed");
        assert!(review < describe, "records are sorted by tool");
        assert!(body.contains("**`/review` skipped:** the head commit and target branch name"));
        assert!(!body.contains("/bogus"));
    }

    #[test]
    fn the_skip_decision_prefers_the_commit() {
        let current = state();
        let mut stored = state();
        stored.head_sha = "7654321".to_owned();
        assert_eq!(skip_reason(&current, &stored, true), Some(SkipReason::Diff));
        assert_eq!(skip_reason(&current, &stored, false), None);
        stored.head_sha = current.head_sha.clone();
        stored.target_branch = "release".to_owned();
        assert_eq!(skip_reason(&current, &stored, true), Some(SkipReason::Diff));
        stored.target_branch = current.target_branch.clone();
        assert_eq!(skip_reason(&current, &stored, false), Some(SkipReason::Commit));
    }

    #[test]
    fn a_commit_and_branch_match_wins_over_the_fingerprint() {
        let current = state();
        assert_eq!(skip_reason(&current, &current, true), Some(SkipReason::Commit));
        let mut no_branch = current.clone();
        no_branch.target_branch = String::new();
        assert_eq!(skip_reason(&no_branch, &no_branch, true), Some(SkipReason::Diff));
        assert_eq!(skip_reason(&no_branch, &no_branch, false), None);
    }

    #[test]
    fn the_fingerprint_drops_hunk_line_numbers_and_sorts() {
        let mut first = FilePatchInfo::new("a.py", "@@ -1,2 +1,2 @@\n-a\n+b\n", EditType::Modified);
        first.num_plus_lines = 1;
        let mut second = FilePatchInfo::new("b.py", "@@ -5 +5 @@\n-c\n+d\n", EditType::Modified);
        second.num_plus_lines = 1;
        let original = diff_fingerprint(&[first.clone(), second.clone()]);

        let mut moved = first.clone();
        moved.patch = "@@ -10,2 +10,2 @@\n-a\n+b\n".to_owned();
        let mut moved_second = second.clone();
        moved_second.patch = "@@ -50 +50 @@\n-c\n+d\n".to_owned();
        assert_eq!(diff_fingerprint(&[moved_second, moved]), original);

        let mut changed = first.clone();
        changed.patch = "@@ -1,2 +1,2 @@\n-a\n+c\n".to_owned();
        assert_ne!(diff_fingerprint(&[changed, second]), original);
    }

    #[test]
    fn the_fingerprint_is_a_sha256_over_the_nul_delimited_pairs() {
        // sha256("a.py\0@@@@\0") computed independently.
        let file = FilePatchInfo::new("a.py", "@@ -1 +1 @@", EditType::Modified);
        let fingerprint = diff_fingerprint(&[file]);
        assert_eq!(fingerprint.len(), 64);
        assert_eq!(
            fingerprint,
            commit_patch_fingerprint([("\0a.py".to_owned(), "@@ -1 +1 @@".to_owned())])
        );
        assert!(fingerprint.chars().all(|character| character.is_ascii_hexdigit()));
    }
}
