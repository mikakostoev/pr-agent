# Brief — agent `a3-prompt` (wave 1)

You are agent **a3-prompt** in a five-agent effort porting PR-Agent to Rust. Your cwd is your own
git worktree; four peers work in sibling worktrees at the same commit. Read `rust/CONVENTIONS.md`,
then `rust/agents/board.md`.

Before any coding:

```bash
export COORD_ROOT=~/.t3/coord/pr-agent-rs-wave1
$COORD_ROOT/coord board
$COORD_ROOT/coord read a3-prompt
$COORD_ROOT/coord claim a3-prompt prompt-render
$COORD_ROOT/coord claim a3-prompt token-count
$COORD_ROOT/coord claim a3-prompt yaml-repair
```

Branch: `feature/rust-prompt`. You own exactly `rust/crates/pragent-prompt/**`. Nothing else.

Start by merging the base: `git fetch origin && git merge origin/rust/integration`.

## What exists

`pragent-core` has `ChatMessage`, `PragentError::Prompt`/`Token`, and `SettingsView`.
`rust/fixtures/tokens.json` (6 cases) and `rust/fixtures/yaml_repair.json` (10 cases) already record
Python output; your tests read those files and compare against their `value` / `error` fields.

## Deliver

1. **Prompt rendering** matching `pr_agent/algo/token_handler.py::TokenHandler`:
   - `minijinja` with an environment configured for Jinja2 compatibility, including the
     `StrictUndefined` behaviour: a variable the template references but the `vars` map lacks must
     be an error naming the variable, never an empty string;
   - the exact whitespace behaviour Python produces (`trim_blocks`/`lstrip_blocks` are **not**
     enabled in the Python environment — verify against a rendered fixture before assuming);
   - custom filters/globals the Python environment provides, if any.
   D4 says rendered prompts are byte-identical to Python. Ask the owner to record prompt fixtures
   (`pr_reviewer_prompts.toml` with a fixed vars map) — do not guess.
2. **Token counting** matching `TokenEncoder`: `tiktoken-rs` with the same model→encoding mapping
   (`gpt*` → `encoding_for_model`, everything else → `o200k_base`), a cache keyed by model that is
   safe under concurrency, and the same fallback when a model is unknown. `tokens` in
   `FilePatchInfo` means the same thing it means in Python.
3. **Token budget** matching `algo/token_budget.py`: `get_max_input_tokens`, the fallback-eligible
   error classes, and the "prompt does not fit" decision. Port the parts `review`/`describe`
   actually call; list what you skipped.
4. **Model-output repair** matching `algo/utils.py`: `load_yaml` and `try_fix_yaml` including the
   `keys_fix_yaml` fallbacks, `sanitize_yaml_control_chars`, `drop_sign_off_after_wrapper_fence`,
   the fence/label stripping rules, and `preserve_null`. The recorded fixtures carry both
   successful parses and exact error classes; match the class, and match the message when it is
   deterministic.
5. **Smaller helpers** if time allows: `get_fence`/`get_suggestion_fence`, `replace_code_tags`,
   `get_user_text`-style mention neutralisation from `algo/mentions/`. Say what you skipped.

Out of scope: `convert_to_markdown_v2` (it renders review sections and needs the finding model —
wave 2), `inline_comment_dedup`, `artifacts`, anything that calls a model.

## Guardrails

- No prompt text in `rust/`. Templates are read from `PR_AGENT_DATA_DIR` with a fallback to
  `pr_agent/settings/`.
- No `regex` pattern that can backtrack quadratically; the Python code documents several
  quadratic traps and the port must not reintroduce them.
- `serde_yaml` is deprecated in spirit: prefer `saphyr`/`yaml-rust2` if it matches better, but pin
  whatever you choose in your crate's `Cargo.toml` and say why in the PR body.

## Gates

```bash
cd rust
cargo fmt --check
cargo clippy -p pragent-prompt --all-targets -- -D warnings
cargo test -p pragent-prompt
cargo xtask parity --topic tokens --topic yaml_repair
```

Any single build over ~2 minutes: stop, move on, report what you could not verify.

## Coordination

`a4-llm` needs the token counter for budgeting; `a5-git` needs nothing from you; wave-2 commands
need the prompt renderer and the YAML repair. Publish `prompt-render`, `token-count` and
`yaml-repair` shapes with `coord decide` as soon as each is real.

Commit (imperative subject), push `-u origin feature/rust-prompt`, draft PR:

```bash
gh pr create --repo mikakostoev/pr-agent --base rust/integration --head feature/rust-prompt --draft
```

Then `coord post a3-prompt all "PR ready: <url> branch feature/rust-prompt head <sha>"`.

Reply with what landed and the last line `PR <full url>, head <sha>, checks and reviews <state>`.
