# Brief — agent `a1-config` (wave 1)

You are agent **a1-config** in a five-agent effort porting PR-Agent to Rust. Your cwd is your own
git worktree; four peers work in sibling worktrees at the same commit. Read `rust/CONVENTIONS.md`,
then `rust/agents/board.md`.

Before any coding:

```bash
export COORD_ROOT=~/.t3/coord/pr-agent-rs-wave1
$COORD_ROOT/coord board
$COORD_ROOT/coord read a1-config
$COORD_ROOT/coord claim a1-config settings-api
```

Branch: `feature/rust-config`. You own exactly `rust/crates/pragent-config/**` and
`rust/crates/pragent-telemetry/**`. Nothing else — no root `Cargo.toml`, no `pragent-core`, no
peer crate, no `scripts/parity`.

Start by merging the base so the tree builds: `git fetch origin && git merge origin/rust/integration`.

## What exists

`pragent-core` already provides `SettingsView` (`ports/settings.rs`), `PragentError::Config`,
`RequestContext` carrying a settings snapshot, and the capability vocabulary. Your crates are the
only place that touches `std::env`, TOML files and secrets.

## Deliver

1. **Settings resolution** in `pragent-config`, matching `pr_agent/config_loader.py` and
   `pr_agent/git_providers/utils.py`:
   - layer order: packaged defaults (`pr_agent/settings/configuration.toml`) → repository
     `.pr_agent.toml` → per-directory settings → environment → request-scoped overrides;
   - `SECTION__KEY` environment form, including values Dynaconf would parse as int/bool/list;
   - merge semantics: keep sibling keys, **replace** overlapping list/dict values (never append);
   - dotted-path lookup, case-insensitive section and key, exactly like `settings.config.model`.
2. **Containment** matching `pr_agent/config_security.py`: the host-only key list, the
   `canonical_setting_name` normalisation, and the sibling-namespace allowlist. A repository
   override of a host-only key must be rejected, not ignored.
3. **Request scoping**: a resolution result must be cheap to clone into
   `RequestContext::settings`, so two concurrent webhooks cannot see each other's repo settings.
   Implement `SettingsView` for your snapshot type.
4. **Secrets** loading order matching `apply_secrets_to_config`: environment first, then the
   gitignored `.secrets.toml` files; a missing file is a warning, never a failure.
5. **`pragent-telemetry`**: `tracing` subscriber setup, a `Metrics` facade with the counters the
   Python code emits (`commands`, `ai_calls`, `tokens`), and an OTLP export behind a feature flag
   that is off by default. No Prometheus scrape server in this wave.
6. **Tests**: a table-driven resolution test with at least 25 cases recorded from Python
   behaviour (defaults, list replacement, env override of a list, host-only rejection,
   per-directory precedence, missing file, malformed TOML). Ask `a2-diff`/`a3-prompt` for nothing:
   your layer must be testable with in-memory inputs and a temp directory.

Out of scope: applying settings to a provider (`apply_repo_settings` needs a provider — wave 2
owns the call site; you own the merge and containment), AWS/GCP secret managers, docs.

## Guardrails

- Do not invent a setting key. Every key you read exists in `pr_agent/settings/configuration.toml`.
- Do not copy the TOML files into `rust/`. Read them from `PR_AGENT_DATA_DIR`, with a fallback to
  the repository path, and say so in the PR body.
- Do not log a setting value that can carry a secret; redact by key name.

## Gates

```bash
cd rust
cargo fmt --check
cargo clippy -p pragent-config -p pragent-telemetry --all-targets -- -D warnings
cargo test -p pragent-config -p pragent-telemetry
```

CI for Rust does not exist yet. Do not wait on checks. Any single build over ~2 minutes: stop,
move on, report what you could not verify.

## Coordination

Publish before you need it: `coord decide a1-config "settings-api: <one line>"` and
`coord post a1-config all "<one line>"`. Answer peers with `coord answer a1-config <topic> "<text>"`.
`a5-git` is blocked on `settings-api`; message it the moment the shape is real, not when you finish.

Commit with an imperative subject (`cargo fmt` first), push `-u origin feature/rust-config`, open a
draft PR:

```bash
gh pr create --repo mikakostoev/pr-agent --base rust/integration --head feature/rust-config --draft
```

Then `coord post a1-config all "PR ready: <url> branch feature/rust-config head <sha>"`.

Ship the smallest green version — one commit, push, PR, stop.

Reply with two short parts: what landed, and the last line
`PR <full url>, head <sha>, checks and reviews <state>`.
