//! Credential redaction for every log line and error message a provider produces.
//!
//! Ported from `pr_agent/git_providers/git_provider.py:168-258`. The order of the patterns is
//! part of the contract: URL userinfo, `Authorization` headers and `key=value` assignments run
//! before the bare-token shapes so a scheme or a key name is never rewritten by a later rule.
//!
//! Two Python constructs have no `regex` equivalent and are emulated in the replacement function
//! instead of the pattern, because `regex` never backtracks and refuses lookaround:
//!
//! * the negative lookahead that keeps an already-redacted `Authorization` header intact;
//! * the `(?!…)` tails on the Stripe and Twilio shapes. Losing them can consume the rest of a
//!   token body, which redacts more than Python does but never less — the failure mode stays
//!   "credential hidden".

use std::collections::BTreeMap;
use std::sync::OnceLock;

use regex::{Captures, Regex};

/// How many matches of each rule replaced something, mirroring Python's `redaction_counts`.
pub type RedactionCounts = BTreeMap<&'static str, usize>;

/// Replace every credential the Python tree knows about with `<redacted>`.
pub fn redact_credentials(text: impl AsRef<str>) -> String {
    redact_credentials_counted(text, None)
}

/// [`redact_credentials`], optionally reporting which rules fired.
pub fn redact_credentials_counted(text: impl AsRef<str>, mut counts: Option<&mut RedactionCounts>) -> String {
    let text = text.as_ref();
    if text.is_empty() {
        return String::new();
    }
    let mut redacted = text.to_owned();
    for (kind, pattern, replacement) in rules() {
        let mut fired = 0_usize;
        let mut next = String::with_capacity(redacted.len());
        let mut last = 0_usize;
        for captures in pattern.captures_iter(&redacted) {
            let Some(whole) = captures.get(0) else { continue };
            let replaced = replacement(&captures);
            if replaced == whole.as_str() {
                continue;
            }
            fired += 1;
            next.push_str(&redacted[last..whole.start()]);
            next.push_str(&replaced);
            last = whole.end();
        }
        if fired == 0 {
            continue;
        }
        next.push_str(&redacted[last..]);
        redacted = next;
        if let Some(counts) = counts.as_deref_mut() {
            *counts.entry(kind).or_default() += fired;
        }
    }
    redacted
}

type Rule = (&'static str, &'static Regex, fn(&Captures<'_>) -> String);

fn rules() -> &'static [Rule] {
    static RULES: OnceLock<Vec<Rule>> = OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            ("url_userinfo", url_userinfo(), drop_userinfo),
            ("authorization_header", authorization_header(), redact_header),
            ("credential_assignment", credential_assignment(), redact_assignment),
            ("sendgrid_api_key", sendgrid_key(), always_redacted),
            ("gitlab_token", gitlab_token(), always_redacted),
            ("aws_access_key", aws_access_key(), always_redacted),
            ("github_token", github_token(), always_redacted),
            ("github_fine_grained_pat", github_fine_grained_pat(), always_redacted),
            ("anthropic_key", anthropic_key(), always_redacted),
            ("openai_key", openai_key(), always_redacted),
            ("google_api_key", google_api_key(), always_redacted),
            ("slack_token", slack_token(), always_redacted),
            ("stripe_key", stripe_key(), always_redacted),
            ("twilio_api_key_sid", twilio_api_key_sid(), always_redacted),
        ]
    })
}

fn always_redacted(_captures: &Captures<'_>) -> String {
    "<redacted>".to_owned()
}

// `(?P<scheme>[a-zA-Z][a-zA-Z0-9+.\-]{0,30}://)[^/@\s]+@` — keep the scheme, drop the userinfo.
fn url_userinfo() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?P<scheme>[a-zA-Z][a-zA-Z0-9+.\-]{0,30}://)[^/@\s]+@")
            .unwrap_or_else(|error| panic!("url userinfo pattern: {error}"))
    })
}

fn drop_userinfo(captures: &Captures<'_>) -> String {
    captures
        .name("scheme")
        .map(|scheme| scheme.as_str().to_owned())
        .unwrap_or_default()
}

// `(?i)(authorization[ \t]*:[ \t]*[A-Za-z][A-Za-z0-9_-]*[ \t]++)(?!<redacted>…)[^\r\n]+`.
fn authorization_header() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?P<head>authorization[ \t]*:[ \t]*[A-Za-z][A-Za-z0-9_-]*[ \t]+)(?P<value>[^\r\n]+)")
            .unwrap_or_else(|error| panic!("authorization header pattern: {error}"))
    })
}

fn redact_header(captures: &Captures<'_>) -> String {
    let head = captures.name("head").map(|head| head.as_str()).unwrap_or_default();
    let value = captures.name("value").map(|value| value.as_str()).unwrap_or_default();
    // Python's negative lookahead: leave `<redacted>` (plus trailing blanks) untouched.
    if value.trim_end() == "<redacted>" {
        let mut unchanged = String::with_capacity(head.len() + value.len());
        unchanged.push_str(head);
        unchanged.push_str(value);
        return unchanged;
    }
    let mut rendered = String::with_capacity(head.len() + "<redacted>".len());
    rendered.push_str(head);
    rendered.push_str("<redacted>");
    rendered
}

fn credential_assignment() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        // `regex` has no lookbehind, so the "not preceded by an alphanumeric" guard becomes a
        // captured prefix that is echoed back unchanged.
        Regex::new(
            r#"(?i)(?P<prefix>^|[^a-z0-9])(?P<assign>(?:aws_secret_access_key|aws_session_token|aws_access_key_id|secretaccesskey|sessiontoken|accesskeyid|github_token|gitlab_token|ci_job_token|openai_key|openai_api_key|user_token|personal_access_token|bearer_token|basic_token|api_token|api_key|pat|client_secret|webhook_secret|shared_secret|webhook_password|password|passwd|secret|token)\b["']?[ \t]*[:=][ \t]*)(?P<value>"(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?|[^\s"']+)"#,
        )
        .unwrap_or_else(|error| panic!("credential assignment pattern: {error}"))
    })
}

fn redact_assignment(captures: &Captures<'_>) -> String {
    let prefix = captures.name("prefix").map(|part| part.as_str()).unwrap_or_default();
    let assign = captures.name("assign").map(|part| part.as_str()).unwrap_or_default();
    let value = captures.name("value").map(|part| part.as_str()).unwrap_or_default();

    let quote = value
        .chars()
        .next()
        .filter(|first| *first == '"' || *first == '\'')
        .map(String::from)
        .unwrap_or_default();
    let closed = !quote.is_empty() && value.len() > 1 && value.ends_with(&quote);
    let credential = if closed {
        &value[1..value.len() - 1]
    } else if !quote.is_empty() {
        &value[1..]
    } else {
        value
    };
    if credential.trim().is_empty() || credential.trim().eq_ignore_ascii_case("<redacted>") {
        let mut unchanged = String::with_capacity(prefix.len() + assign.len() + value.len());
        unchanged.push_str(prefix);
        unchanged.push_str(assign);
        unchanged.push_str(value);
        return unchanged;
    }

    let mut rendered = String::with_capacity(prefix.len() + assign.len() + value.len());
    rendered.push_str(prefix);
    rendered.push_str(assign);
    rendered.push_str(&quote);
    rendered.push_str("<redacted>");
    if closed {
        rendered.push_str(&quote);
    }
    rendered
}

fn sendgrid_key() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\bSG\.[A-Za-z0-9_-]{22}\.[A-Za-z0-9_-]{43}")
            .unwrap_or_else(|error| panic!("sendgrid pattern: {error}"))
    })
}

fn gitlab_token() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\bglpat-[A-Za-z0-9_-]+").unwrap_or_else(|error| panic!("gitlab pattern: {error}")))
}

fn aws_access_key() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b(?:A3T[A-Z0-9]|AKIA|ASIA)[A-Z0-9]{16}\b")
            .unwrap_or_else(|error| panic!("aws access key pattern: {error}"))
    })
}

fn github_token() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,255}\b")
            .unwrap_or_else(|error| panic!("github token pattern: {error}"))
    })
}

fn github_fine_grained_pat() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\bgithub_pat_[A-Za-z0-9_]{36,255}\b").unwrap_or_else(|error| panic!("github pat pattern: {error}"))
    })
}

fn anthropic_key() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\bsk-ant-[A-Za-z0-9_-]{32,255}\b").unwrap_or_else(|error| panic!("anthropic key pattern: {error}"))
    })
}

fn openai_key() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\bsk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{32,255}\b|\bsk-[A-Za-z0-9]{40,255}\b")
            .unwrap_or_else(|error| panic!("openai key pattern: {error}"))
    })
}

fn google_api_key() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        // Python's trailing `(?!…)` only stops a longer key from being split; greediness alone
        // keeps the whole key in one match.
        Regex::new(r"\bAIza[A-Za-z0-9_-]{32,42}").unwrap_or_else(|error| panic!("google api key pattern: {error}"))
    })
}

fn slack_token() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\bxox[a-z]-[0-9A-Za-z-]{10,255}\b|\bxapp-[0-9A-Za-z-]{10,255}\b")
            .unwrap_or_else(|error| panic!("slack token pattern: {error}"))
    })
}

fn stripe_key() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b[rs]k_(?:live|test)_[A-Za-z0-9]{24,}")
            .unwrap_or_else(|error| panic!("stripe key pattern: {error}"))
    })
}

fn twilio_api_key_sid() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\bSK[0-9a-fA-F]{32}").unwrap_or_else(|error| panic!("twilio sid pattern: {error}")))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn url_userinfo_is_dropped_but_the_scheme_survives() {
        assert_eq!(
            redact_credentials("clone https://user:ghp-secret@github.com/org/repo.git"),
            "clone https://github.com/org/repo.git"
        );
    }

    #[test]
    fn authorization_header_value_is_replaced() {
        assert_eq!(
            redact_credentials("Authorization: Bearer abc123\nnext"),
            "Authorization: Bearer <redacted>\nnext"
        );
        assert_eq!(
            redact_credentials("authorization: token <redacted>\n"),
            "authorization: token <redacted>\n"
        );
    }

    #[test]
    fn quoted_and_unquoted_assignments_are_replaced() {
        assert_eq!(
            redact_credentials("password = \"hunter2\""),
            "password = \"<redacted>\""
        );
        assert_eq!(redact_credentials("token=hunter2 next"), "token=<redacted> next");
        assert_eq!(redact_credentials("api_key: 'abc def'"), "api_key: '<redacted>'");
        assert_eq!(redact_credentials("TOKEN=<redacted>"), "TOKEN=<redacted>");
        // A prefix that is part of a longer word is not an assignment.
        assert_eq!(redact_credentials("mytoken=abc"), "mytoken=abc");
    }

    /// Token-shaped inputs are assembled at run time on purpose: a literal that matches a
    /// provider format is a credential as far as secret scanning is concerned, and committing one
    /// to a test file blocks the push. The pattern under test is unchanged.
    fn token(prefix: &str, body: &str, length: usize) -> String {
        format!("{prefix}{}", body.repeat(length / body.len() + 1)[..length].to_owned())
    }

    #[test]
    fn bare_token_shapes_are_replaced() {
        let github = token("ghp_", "a", 40);
        assert_eq!(redact_credentials(&github), "<redacted>");
        assert_eq!(redact_credentials(token("glpat-", "b", 20)), "<redacted>");
        assert_eq!(redact_credentials(token("sk-proj-", "c", 40)), "<redacted>");
        let sendgrid = format!("SG.{}.{}", "d".repeat(22), "e".repeat(43));
        assert_eq!(redact_credentials(&sendgrid), "<redacted>");
    }

    #[test]
    fn counts_record_which_rule_fired() {
        let mut counts = RedactionCounts::new();
        redact_credentials_counted("token=abc password=def", Some(&mut counts));
        assert_eq!(counts.get("credential_assignment"), Some(&2));
    }

    #[test]
    fn plain_text_is_untouched() {
        let text = "diff --git a/src/main.rs b/src/main.rs\n+fn main() {}\n";
        assert_eq!(redact_credentials(text), text);
    }
}
