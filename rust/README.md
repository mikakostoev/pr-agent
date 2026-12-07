# Rust port of PR-Agent

The Rust implementation lives beside the Python implementation on purpose. `pr_agent/` stays
the reference that CI runs and that ships; `rust/` is the port, added one verified crate at a
time. Nothing here changes the Python package, its prompts, or its configuration.

## What is here

```
rust/
├── Cargo.toml            workspace manifest and every dependency pin
├── CONVENTIONS.md        frozen shared decisions for the parallel agents (read first)
├── rust-toolchain.toml   1.98.1, edition 2024
├── crates/
│   └── pragent-core/     shared types, capabilities, errors, port traits
├── fixtures/             behaviour recorded from the Python implementation
├── xtask/                developer tasks (fixture validation, parity)
└── agents/               wave-0 fan-out kit: board, briefs, worktree setup
```

Crates that do not exist yet are listed in `CONVENTIONS.md` with the Python modules they own.

## Compatibility contract

Three things are shared data, not ported code. They are read from the Python tree and never
copied into `rust/`:

| Shared data | Location | Why |
|---|---|---|
| prompts | `pr_agent/settings/*_prompts.toml` | a forked prompt silently changes model behaviour |
| configuration | `pr_agent/settings/configuration.toml` | defaults and generated docs come from it |
| translations, ignore lists, language map | `pr_agent/settings/i18n/`, `ignore.toml`, `language_extensions.toml` | same reason |

`PR_AGENT_DATA_DIR` points the binary at that directory at runtime; the release build embeds the
same files with `include_str!` so a standalone binary still works.

## Parity fixtures

`rust/fixtures/<topic>.json` is recorded from the live Python code:

```bash
PYTHONPATH=. .venv/bin/python scripts/parity/record.py --list
PYTHONPATH=. .venv/bin/python scripts/parity/record.py --topic yaml_repair
cargo xtask parity --topic yaml_repair
```

A case is `{ id, input, <function name>: { ok, value } | { ok, error, message } }`. The crate that
ports a topic adds a test that reads the same file and compares its own output with `value`, so
"I ported it faithfully" is a test result rather than a claim.

Recorded failures are cases, not accidents: `not_yaml` records the exact error a model answer
that is not YAML produces, and the port must produce the same class of failure.

## Gates

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo xtask parity
```

While a wave of agents is running, each agent runs only its own crate's gates; the integration
owner runs the full set once on the merged tree.

## Wave status

| Wave | Scope | State |
|---|---|---|
| 0 | workspace, `pragent-core` types/traits, fixture harness, agent kit | done |
| 1 | `pragent-config`, `pragent-diff`, `pragent-prompt`, `pragent-llm`, `pragent-git` (GitHub, plain diff, local) | ready to fan out |
| 2 | `pragent-commands` (review, describe, ask, labels, config, help), `pragent-server`, `pragent-cli` | blocked on wave 1 |
| 3 | GitLab, Bitbucket, Azure DevOps, Gitea, Gerrit, CodeCommit, packaging and docs | blocked on wave 2 |

Milestone M1 is the first release candidate: `review`, `describe`, `ask`, `generate_labels`,
`config`, `help` against GitHub, plain-diff and local providers, through both the CLI and the
GitHub App webhook.
