//! Rendering parity against the packaged prompts.
//!
//! The fixture here is a *digest* rather than rendered text: `rust/` must not hold prompt text,
//! and the templates live only in `pr_agent/settings/`. The expected `len`/`sha256` pair was
//! recorded by rendering the real template with the `prompt_vars` map below under
//! `SandboxedEnvironment(undefined=StrictUndefined)` (Jinja2 3.1.6, the version `pyproject.toml`
//! pins) with no `trim_blocks`/`lstrip_blocks`; the same recorded pair belongs in
//! `rust/fixtures/prompt_render.json` once the parity recorder carries a `prompt_render` topic.
//!
//! The variables are deliberately awkward: a multi-line description with CRLF, a value that itself
//! contains `{{ }}`, a list of tickets with optional fields, and an artifact context that a
//! template reaches through `.get()`.

use pragent_prompt::PromptRenderer;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn prompt_vars() -> Value {
    json!({
        "artifact_context": {
            "instructions": "Prefer findings backed by a CI artifact.",
            "artifacts": [
                {
                    "start_marker": "<!--start-->",
                    "label": "coverage",
                    "content": "line 12 uncovered",
                    "end_marker": "<!--end-->"
                }
            ]
        },
        "branch": "feature/retry",
        "conversation_history": "user: why twice?\nassistant: because the API is flaky.\n",
        "date": "2026-02-03",
        "description": "Adds a bounded retry around the fetch call.\r\n\r\n- retry twice\r\n- keep the timeout",
        "diff": "== file.py ==\n@@ -1,2 +1,3 @@\n def fetch():\n-    return 1\n+    return 2\n",
        "extra_instructions": "Focus on the retry bound.\n",
        "language": "English",
        "questions": "Is the retry bounded?\n\n{{ not a template }}\n",
        "related_tickets": [
            {
                "ticket_id": "PROJ-1",
                "ticket_url": "https://example.test/1",
                "title": "Add retry",
                "labels": ["bug"],
                "body": "Retry twice."
            },
            {
                "ticket_id": "PROJ-2",
                "ticket_url": "https://example.test/2",
                "title": "Keep timeout",
                "labels": [],
                "requirements": "",
                "body": "Keep the timeout."
            }
        ],
        "related_tickets_omitted": true,
        "repo_context": "Files in repo: a.py, b.py",
        "skills_context": "### Skill: review\n- be terse\n",
        "title": "Add retry to the fetch client"
    })
}

/// The packaged template, or `None` when this crate is built outside the Python tree.
fn packaged_prompt(section: &str) -> Option<(String, String)> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../pr_agent/settings/pr_questions_prompts.toml"
    );
    let text = std::fs::read_to_string(path).ok()?;
    let parsed: toml::Value = text.parse().ok()?;
    let section = parsed.get(section)?;
    let system = section.get("system")?.as_str()?.to_string();
    let user = section.get("user")?.as_str()?.to_string();
    Some((system, user))
}

fn digest(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    format!("{:x}", hasher.finalize())
}

#[test]
fn packaged_questions_prompt_renders_like_python() {
    let Some((system, user)) = packaged_prompt("pr_questions_prompt") else {
        // The crate also builds on its own; the parity corpus is authoritative when it is there.
        return;
    };
    let rendered = PromptRenderer::new()
        .render_pair(&system, &user, &prompt_vars())
        .expect("the packaged template renders with a complete variables map");

    assert_eq!(rendered.system.chars().count(), 1058);
    assert_eq!(
        digest(&rendered.system),
        "c489cc9ef955876df584366daa3fb6c4ae3d3bc283c105fae607df715bdd7609"
    );
    assert_eq!(rendered.user.chars().count(), 1442);
    assert_eq!(
        digest(&rendered.user),
        "13d365ecae304259de1553c94eeaa44fbc0efe3f9a5567af61e25d81e076081d"
    );
}
