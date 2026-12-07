# Brief — agent `a5-git` (wave 1)

You are agent **a5-git** in a five-agent effort porting PR-Agent to Rust. Your cwd is your own git
worktree; four peers work in sibling worktrees at the same commit. Read `rust/CONVENTIONS.md`, then
`rust/agents/board.md`.

Before any coding:

```bash
export COORD_ROOT=~/.t3/coord/pr-agent-rs-wave1
$COORD_ROOT/coord board
$COORD_ROOT/coord read a5-git
$COORD_ROOT/coord claim a5-git provider-trait
```

Branch: `feature/rust-git`. You own exactly `rust/crates/pragent-git/**`. Nothing else.

Start by merging the base: `git fetch origin && git merge origin/rust/integration`.

## What exists

`pragent-core::ports::GitProvider` is frozen for M1 (~28 methods: identity, diff files, comments,
persistent comments, reactions, labels, repo settings files, clone, links) with the same
`&self` async shape and Python-parity defaults. `pragent-core::capability` holds the capability
vocabulary. **You do not edit `pragent-core`**: if a method or a field is wrong or missing, raise it
on the board (`coord question a5-git provider-trait "..."`) and work around it for now.

## Deliver (M1 providers only: `github`, `plain_diff`, `local_git`)

1. **Provider factory** mirroring `pr_agent/git_providers/__init__.py`: URL/repo detection, provider
   selection, `is_supported` wiring from each provider's refused capability list, and the
   credential-redaction helpers from `git_providers/git_provider.py` (`_URL_USERINFO_RE` and
   friends) applied to every log line and error. Nothing prints a token.
2. **GitHub** from `git_providers/github_provider.py` (3 407 lines) — the M1 subset:
   - client: `reqwest`, REST + the GraphQL endpoint where Python uses it, pagination limits, the
     diff-fetch fallback when the files endpoint truncates (the 3 000-file case) and the
     `IncompleteFilesError` notice path;
   - `get_diff_files` with `FilePatchInfo`, `get_languages`, `get_commit_messages`,
     `get_pr_description_full`, `get_pr_branch`, `get_user_id`;
   - publishing: `publish_description`, `publish_comment`, `publish_inline_comment(s)`,
     `publish_persistent_comment` (edit-in-place + update notice + thread mode),
     `edit_comment`, `remove_comment`, `remove_initial_comment`, reactions;
   - `get_repo_settings_files`/`get_repo_file` for `.pr_agent.toml`;
   - labels, head SHA, `line_link`.
3. **plain diff** from `git_providers/plain_diff_provider.py` and **local git** from
   `git_providers/local_git_provider.py` (clone/read only; `git2`, no shelling out where a library
   call exists).
4. **Repo settings application call site**: `apply_repo_settings` lives in `git_providers/utils.py`
   and needs `pragent-config`. Call it through the `SettingsView`/config API that `a1-config`
   publishes; if that API is not ready, keep a single `configure()` seam and say so in the PR body
   rather than reimplementing merge rules.
5. **Tests**: recorded-response tests with `wiremock` for every M1 GitHub call you implement
   (success, 404, 401, 429, truncated files, rate-limit headers), plus plain-diff and local-git
   tests that need no network. Store the JSON as test data under `rust/crates/pragent-git/tests/`.
   No live token, no live PR.

Out of scope: GitLab, Bitbucket (cloud and server), Azure DevOps, Gitea, Gerrit, CodeCommit,
`similar_issue` providers, webhook handling.

## Guardrails

- Never write a credential into a URL, a log line, an error message or a fixture.
- Do not invent a REST path: cite the Python call (`file:line`) in a comment next to each endpoint.
- Timeouts and retries come from settings (`config.http_timeout`, retry settings); no hard-coded
  sleeps and no polling loops.
- If a capability is not implemented, `is_supported` must refuse it so a command skips — do not
  return an empty list that looks like "no changes".

## Gates

```bash
cd rust
cargo fmt --check
cargo clippy -p pragent-git --all-targets -- -D warnings
cargo test -p pragent-git
cargo xtask parity --topic diff_patch
```

Any single build over ~2 minutes: stop, move on, report what you could not verify.

## Coordination

You are the most-blocked agent: `a2-diff` owns the parser for provider diffs, `a1-config` owns the
settings API, `a3-prompt` owns token counts. Publish your trait gaps early with
`coord decide`/`coord post a5-git all`.

Commit (imperative subject), push `-u origin feature/rust-git`, draft PR:

```bash
gh pr create --repo mikakostoev/pr-agent --base rust/integration --head feature/rust-git --draft
```

Then `coord post a5-git all "PR ready: <url> branch feature/rust-git head <sha>"`.

Reply with what landed and the last line `PR <full url>, head <sha>, checks and reviews <state>`.
