# Rust port — frozen conventions

This file is the single source of truth for shared decisions across the parallel agents that
build the Rust port. Do not re-litigate an entry here; claim the matching topic on the
coordination board and publish one line instead. Changing an entry is the parent's call.

## Relationship to the Python tree (read this first)

- The Python tree at the repository root stays the reference implementation and stays green.
  Nothing in `pr_agent/` is deleted, renamed or reformatted while the port is in progress.
- **Prompts, configuration, i18n and ignore lists are shared data, not ported code.**
  `pr_agent/settings/*.toml` remains the only copy. The Rust crates load those files (at
  runtime via `PR_AGENT_DATA_DIR`, embedded with `include_str!` for the binary fallback) and
  never keep a forked TOML under `rust/`. A prompt edit is a Python-side edit.
- Behaviour is compared against Python through recorded fixtures, not by reading Python and
  guessing: `rust/fixtures/<topic>/*.json` is produced by `scripts/parity/record.py` from the
  live Python code and re-checked with `cargo xtask parity`. A crate that changes a fixture is
  either fixing a bug or breaking parity — say which in the PR body.

## Toolchain

- Rust `1.98.1` (pinned in `rust/rust-toolchain.toml`), edition 2024, resolver 3.
- `cargo fmt` with `rust/max_width = 120` (`rust/rustfmt.toml`), `cargo clippy --all-targets`.
- Async runtime: `tokio` (multi-thread). HTTP: `reqwest`. Server: `axum`. No second HTTP
  client, no second runtime, no blocking I/O inside an async fn (use `spawn_blocking`).

## Layout and ownership

`rust/crates/*` — one crate per concern; `rust/xtask` — developer tasks.

| Crate | Concern | Python counterpart |
|---|---|---|
| `pragent-core` | shared types, errors, capabilities, port traits | `algo/types.py`, `git_providers/git_provider.py` (types) |
| `pragent-config` | settings resolution | `config_loader.py`, `config_security.py`, `algo/setting_utils.py` |
| `pragent-diff` | unified-diff parsing, compression, filtering | `algo/git_patch_processing.py`, `algo/file_filter.py`, `git_providers/diff_parsing.py` |
| `pragent-prompt` | Jinja rendering, token budget, model-output repair | `algo/token_handler.py`, `algo/token_budget.py`, `algo/utils.py` (YAML), `algo/code_fence.py` |
| `pragent-llm` | model providers, retries, streaming, usage | `algo/ai_handlers/*` |
| `pragent-git` | providers and publishing | `git_providers/*`, `git_providers/utils.py` |
| `pragent-commands` | command implementations | `commands/*` |
| `pragent-server` | webhooks, HTTP apps, task store | `servers/*`, `mosaico/*` |
| `pragent-cli` | binary entry point, doctor | `cli.py`, `doctor.py` |
| `pragent-telemetry` | tracing, metrics, otel | `telemetry/*` |

Only the owning agent edits a crate, including its `tests/`, fixtures and `Cargo.toml`.
Cross-crate needs go through the board, not through an edit.

## Error vocabulary (frozen)

- Libraries return `Result<T, pragent_core::PragentError>` (`pragent_core::Result`). `anyhow`
  is allowed only in the binary crate (`pragent-cli`) and in `xtask`, never in a library.
- `PragentError` variants are named by *what failed*, not by which crate raised it. Adding a
  variant is a shared change: post it, then let the `pragent-core` owner land it.
- Provider failures carry `ProviderError { provider, kind, status, message }`. `kind` is the
  only thing callers branch on; an HTTP status is diagnostic data.
- `PragentError::Unsupported { capability }` replaces a Python `is_supported()` false branch
  that would otherwise be a silent no-op: a capability a provider does not implement must
  fail loudly where Python silently skipped, and the caller decides to skip.
- Never `unwrap()`/`expect()` on provider or model output. `unwrap()` in library code fails
  the gate; test files opt out with `#![allow(clippy::unwrap_used)]`.
  `todo!()`/`unimplemented!()` may exist only in `pragent-core` port stubs while a wave is in
  flight, never on a branch that has an open PR.

## Capabilities (frozen)

Python's `is_supported("<string>")` becomes `Capability` (no strings at call sites). The full
vocabulary found in the Python tree:

`push_code`, `gfm_markdown`, `get_issue_comments`, `get_labels`, `edit_comment`,
`remove_comment`, `markdown_backslash_escapes`, `head_ci_status`, `head_staleness`,
`author_human_check`.

Unknown names arrive from host configuration and provider code, so `Capability::Other(String)`
exists and `FromStr` never fails. Containment is preserved: `supports()` is the only query,
and each provider declares its unsupported set the way its Python `is_supported` does.

## Port traits (frozen shapes)

`pragent-core::ports` owns the trait definitions so a provider, a model handler and a command
can be written in three different crates in the same wave:

- `ports::GitProvider` — M1 surface (identity, diff files, comments, labels, settings files,
  clone, links). Wave 3 providers add methods **with default impls** so existing providers keep
  compiling; a required method may only be added by the `pragent-core` owner in a wave-0-style
  change.
- `ports::AiHandler` — one `complete(ChatRequest) -> ChatResponse` entry point; streaming and
  provider-specific extras travel in `ChatRequest::params` (`serde_json::Value`).
- `ports::SettingsView` — dotted-path lookup over a `serde_json::Value` snapshot, matching the
  Dynaconf shape (`config.model`, `pr_reviewer.require_score_review`).
- `ports::OutputSink` — where a command's rendered artifact goes; publishing providers and the
  CLI's stdout/dry-run sinks implement it.

The data types that cross a trait boundary live in `pragent-core` (`types`, `llm`), so no crate
depends on another crate just for a struct.

## Request-scoped state

`pragent_core::context` replaces `starlette_context`: `with_request_context(ctx, fut)` wraps a
request, `current()` returns a clone for nested calls. Settings snapshots for a request travel
in `RequestContext` so two concurrent webhooks cannot observe each other's repo settings.

## Hard rules carried over from the Python project

- Configuration is read through `SettingsView`, never from `std::env` directly outside
  `pragent-config`. New keys land in `pr_agent/settings/configuration.toml` first (with a
  one-line comment under 160 characters and a docs pointer where the detail lives).
- No polling loops. Wait on a signal/timeout; the Python `github_polling` adapter is a
  deliberate exception and needs an explicit allow-rule from the parent.
- Regular expressions are linear-time: no nested or adjacent unbounded quantifiers, no
  unbounded leading quantifier in an unanchored search, and user-supplied patterns get a length
  cap before compilation.
- Secrets never appear in logs, errors, fixture files or PR bodies. Redaction lives with the
  provider that owns the credential.
- Generated docs (`docs/docs/usage-guide/configuration_reference.md`) stay generated; the
  Rust generator must byte-match the Python output before it replaces anything.

## Gates

Narrow, while a wave is in flight (run only your own crate):

```
cargo fmt --check
cargo clippy -p <crate> --all-targets -- -D warnings
cargo test -p <crate>
cargo xtask parity --topic <your-topic>
```

Full, run by the parent on the merged tree only:

```
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo xtask parity
cargo build --release -p pragent-cli
PYTHONPATH=. uv run pytest tests/unittest -q   # Python suite must stay at its baseline
```

### macOS build environment (this machine)

`PATH` puts Homebrew LLVM before the Apple toolchain, so `cc` resolves to the Homebrew clang and
crates that compile C (for example `aws-lc-sys`, pulled in by `rustls`) fail with `stdlib.h file
not found`. Run every gate that can reach such a crate with the Apple toolchain and the SDK:

```bash
SDKROOT=$(xcrun --show-sdk-path) CC=/usr/bin/clang cargo test -p <crate>
```

This is a machine fact, not a project decision: CI on Linux needs nothing extra. Add the prefix
only when a build fails on `aws-lc-sys`, `ring` or another C dependency.

No agent runs the full gate while peers are working. Any single build over roughly two minutes:
stop, move on, and report what you could not verify. CI for the Rust job does not exist until
the parent adds it, so nobody waits on checks.

## Commits, branches, PRs

- Branch: `feature/rust-<area>`. Commit subject in the repo's imperative style, e.g.
  `add rust diff parser with parity fixtures`.
- One commit, one push, one **draft** PR per agent: `## What`, `## Why`, `## Changes`,
  `## Risk`, `## Tested`, under ~350 words, ending with what was *not* verified.
- Never push to `main`, never force-push, never merge, never edit a peer's crate or the root
  `rust/Cargo.toml` (workspace members are globbed, so nothing needs to be added there).
- `Cargo.lock` is regenerated once per wave by the integration owner, never by a feature agent.
