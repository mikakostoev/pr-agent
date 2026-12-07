# Rust PR-Agent — parallel agents, wave 1

Read `rust/CONVENTIONS.md` and this board before writing code. Append to this file, never rewrite
history. Decisions already made by the owner are in *Decision log* and are not up for debate.

## Mission

Port the five foundation crates of the Rust PR-Agent so that wave 2 can write commands, the
webhook server and the CLI against frozen traits:

`pragent-config`, `pragent-diff`, `pragent-prompt`, `pragent-llm`, `pragent-git` (GitHub,
plain-diff, local providers only).

Deliberately not in this wave: commands, servers, CLI, GitLab/Bitbucket/Azure/Gitea/Gerrit/
CodeCommit, Docker, GitHub Action, workflow edits, docs.

## Decision log (owner)

| # | Decision |
|---|---|
| D1 | The port lives in `rust/` beside the Python tree. Python is not modified, not deleted, not reformatted. |
| D2 | M1 scope: `review`, `describe`, `ask`, `generate_labels`, `config`, `help`; providers GitHub + plain-diff + local. Everything else is wave 3. |
| D3 | M1 model backends: OpenAI-compatible, Azure OpenAI, Anthropic, Bedrock, Vertex, OpenRouter. A configured backend outside that list must fail with a clear `Unsupported`, never silently fall back. |
| D4 | Deterministic output is byte-identical to Python (rendered prompts, comment markers, headers, footers, diff rendering, token counts, config resolution). Model-authored prose is compared semantically through fixtures, because it is not reproducible. |
| D5 | The Python suite is frozen: agents do not edit `pr_agent/` or `tests/`, and do not gate on the Python suite. It stays green for the shipping implementation. |
| D6 | The owner may edit `.github/workflows/*`, `docker/*`, `action.yaml`, `pyproject.toml` in wave 3. Agents never touch them. |
| D7 | Branches and draft PRs live in the fork `mikakostoev/pr-agent` against base `rust/integration`. Nothing is pushed to `The-PR-Agent/pr-agent`. If the fork is unavailable, the owner merges local branches and no PR is opened. |

## Ownership (wave 1)

Only touch your own paths. Editing a peer's crate — even to help — fails review.

| Agent | Branch | Owns |
|---|---|---|
| `a1-config` | `feature/rust-config` | `rust/crates/pragent-config/**`, `rust/crates/pragent-telemetry/**` |
| `a2-diff` | `feature/rust-diff` | `rust/crates/pragent-diff/**` |
| `a3-prompt` | `feature/rust-prompt` | `rust/crates/pragent-prompt/**` |
| `a4-llm` | `feature/rust-llm` | `rust/crates/pragent-llm/**` |
| `a5-git` | `feature/rust-git` | `rust/crates/pragent-git/**` |

Nobody edits `rust/Cargo.toml`, `rust/crates/pragent-core/**`, `rust/xtask/**`,
`scripts/parity/**`, `pr_agent/**`, `tests/**` or another agent's crate. Workspace members are
globbed, so a new crate needs no manifest edit. `Cargo.lock` is regenerated once by the owner on
the integration branch.

## Topics to claim first

Claim with `coord claim <agent> <topic>`, publish the shape with `coord decide`, and message the
peer who is blocked.

| Topic | Owner | What must be frozen |
|---|---|---|
| `settings-api` | `a1-config` | constructor, layer order, per-request snapshot type, how `SettingsView` is implemented |
| `coercion-api` | `a1-config` | how a TOML list / plain string / env-parsed int is normalised |
| `diff-codec` | `a2-diff` | `FilePatchInfo` in/out, hunk rendering, filename quoting, `-1` sentinels |
| `prompt-render` | `a3-prompt` | `minijinja` environment setup, undefined-variable behaviour, whitespace control |
| `token-count` | `a3-prompt` | encoder cache keyed by model, fallback encoding, `tokens` field meaning |
| `yaml-repair` | `a3-prompt` | `load_yaml` / `try_fix_yaml` error classes and return shapes |
| `llm-request` | `a4-llm` | `ChatRequest::params` keys per backend, retry and fallback-model policy |
| `provider-trait` | `a5-git` | anything `pragent-core` needs to add; propose, do not edit |

## Gates

Narrow, while peers are running — only your crate:

```bash
cd rust
cargo fmt --check
cargo clippy -p <your-crate> --all-targets -- -D warnings
cargo test -p <your-crate>
cargo xtask parity --topic <your-topic>
```

Baseline on `feature/rust-integration` at wave start: `pragent-core` 24 tests, 21 parity cases in
3 topics, workspace clippy clean. Never lower it.

CI for Rust does not exist yet: nobody waits on checks, retries them, or watches a PR. Any single
build over ~2 minutes: stop, move on, report what you could not verify.

## Base and stacking

```bash
git fetch origin
git merge origin/rust/integration
```

Open the PR as a **draft**; when the base already contains other agents' work the body says
"stacked on `rust/integration`".

## Pull requests

```bash
gh pr create --repo mikakostoev/pr-agent --base rust/integration --head <branch> --draft
```

Never push to `rust/integration` or `main`, never force-push, never merge, never target another
remote. Body: `## What`, `## Why`, `## Changes` (≤8 bullets), `## Risk`, `## Tested`, under ~350
words, naming what was *not* verified.

When the PR exists: `coord post <you> all "PR ready: <url> branch <branch> head <sha>"`.
