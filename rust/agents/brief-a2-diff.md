# Brief — agent `a2-diff` (wave 1)

You are agent **a2-diff** in a five-agent effort porting PR-Agent to Rust. Your cwd is your own git
worktree; four peers work in sibling worktrees at the same commit. Read `rust/CONVENTIONS.md`, then
`rust/agents/board.md`.

Before any coding:

```bash
export COORD_ROOT=~/.t3/coord/pr-agent-rs-wave1
$COORD_ROOT/coord board
$COORD_ROOT/coord read a2-diff
$COORD_ROOT/coord claim a2-diff diff-codec
```

Branch: `feature/rust-diff`. You own exactly `rust/crates/pragent-diff/**`. Nothing else.

Start by merging the base: `git fetch origin && git merge origin/rust/integration`.

## What exists

`pragent-core` has `FilePatchInfo`, `EditType`, `PrCommit`, `IncrementalPr`, `PragentError::Diff`.
`rust/fixtures/diff_patch.json` already records Python output for five diff cases; your tests read
that file and compare against its `value` fields.

## Deliver

Port, in this order, from `pr_agent/algo/`:

1. `git_patch_processing.py` — `split_diff_lines`, `quote_diff_filename`, `count_patch_lines`,
   `to_hunk_only_patch`, `extend_patch`/`process_patch_lines` (including the
   `patch_extra_lines_before/after` behaviour and the `check_if_hunk_lines_matches_to_file`
   alignment fallback), `handle_patch_deletions`, `omit_deletion_hunks`, `should_skip_patch`,
   `decouple_and_convert_to_hunks_with_lines_numbers`, `extract_hunk_lines_from_patch`.
2. `git_providers/diff_parsing.py` — the provider diff splitter, including `\\ No newline at end of
   file` handling and quoted filenames.
3. `algo/file_filter.py` — glob translation, `filter_ignored_with_status`, and the timed-regex
   behaviour: a user-supplied pattern gets a length cap before compilation and the search is
   linear-time (see the repo's review checklist).
4. `algo/unchanged_diff.py` and `algo/language_handler.py` — language detection from
   `pr_agent/settings/language_extensions.toml` (read the shared file, do not copy it).
5. Optional if time allows: `algo/deterministic_risk.py`, `algo/structural_reach.py`. Say in the PR
   what you skipped rather than half-porting it.

Semantics that must match exactly (D4 in the board): hunk headers, line numbering, the `-1`
sentinels on unset counters, and the exact text of the "file could not be reviewed" markers.

## Tests

- Extend `rust/fixtures/diff_patch.json` only through `scripts/parity/record.py` additions
  requested from the owner — you do not edit `scripts/parity/` and you do not hand-write a fixture.
  Instead add Rust unit tests with hand-computed expectations for anything not yet recorded, and
  list the cases you want recorded in your PR body.
- Deterministic, offline, no network, no `git` subprocess.

## Guardrails

- No `regex` crate pattern with adjacent unbounded quantifiers; cap user-supplied glob/pattern
  length before compiling.
- Do not change `pragent-core` types. If `FilePatchInfo` is missing a field the Python version
  has, open a board question (`coord question a2-diff provider-trait "..."`) and continue with what
  exists; the owner lands `pragent-core` changes between waves.
- Binary or invalid UTF-8 content is a case, not a crash: return a typed error or a
  `content_fetch_failed` file, matching Python.

## Gates

```bash
cd rust
cargo fmt --check
cargo clippy -p pragent-diff --all-targets -- -D warnings
cargo test -p pragent-diff
cargo xtask parity --topic diff_patch
```

Any single build over ~2 minutes: stop, move on, report what you could not verify.

## Coordination

`coord decide a2-diff "diff-codec: <one line>"` before `a5-git` needs the parser, and post it.
`a5-git` consumes your public API for provider diffs; `a3-prompt` consumes hunk rendering for token
budgeting. Publish the shape early.

Commit (imperative subject), push `-u origin feature/rust-diff`, draft PR:

```bash
gh pr create --repo mikakostoev/pr-agent --base rust/integration --head feature/rust-diff --draft
```

Then `coord post a2-diff all "PR ready: <url> branch feature/rust-diff head <sha>"`.

Reply with what landed and the last line `PR <full url>, head <sha>, checks and reviews <state>`.
