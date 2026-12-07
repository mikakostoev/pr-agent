# Brief — agent `a4-llm` (wave 1)

You are agent **a4-llm** in a five-agent effort porting PR-Agent to Rust. Your cwd is your own git
worktree; four peers work in sibling worktrees at the same commit. Read `rust/CONVENTIONS.md`, then
`rust/agents/board.md`.

Before any coding:

```bash
export COORD_ROOT=~/.t3/coord/pr-agent-rs-wave1
$COORD_ROOT/coord board
$COORD_ROOT/coord read a4-llm
$COORD_ROOT/coord claim a4-llm llm-request
```

Branch: `feature/rust-llm`. You own exactly `rust/crates/pragent-llm/**`. Nothing else.

Start by merging the base: `git fetch origin && git merge origin/rust/integration`.

## What exists

`pragent-core` has `ChatRequest`, `ChatMessage`, `ChatResponse`, `Usage`, `AiError`/`AiErrorKind`
and the `AiHandler` trait, plus `SettingsView` for reading `config.model` and friends. The trait is
already object-safe and has a non-streaming default, so you implement, not change it.

## Deliver (D3: six backends in M1)

1. **OpenAI-compatible core**: one `reqwest` client implementation covering
   `/chat/completions` for OpenAI, Azure OpenAI (deployment path, `api-version`, `api-key` header),
   OpenRouter (`HTTP-Referer`/`X-Title`, provider routing extras), and OpenAI-compatible base URLs
   (`OPENAI.API_BASE`). Streaming via SSE, non-streaming via JSON.
2. **Anthropic**: `messages` API, system prompt hoisting, `max_tokens` required, prompt caching
   control blocks and adaptive-thinking parameters carried through `ChatRequest::params`.
3. **Bedrock** and **Vertex**: SigV4 signing and Google OAuth respectively. Keep each behind a
   cargo feature (`bedrock`, `vertex`) so the default build stays lean; both must compile in CI
   *of your crate* (`cargo check -p pragent-llm --features bedrock,vertex`) and be honest in the PR
   body about what you could not exercise without credentials.
4. **Policy layer** shared by all backends, from `algo/ai_handlers/litellm_ai_handler.py`:
   - retry with exponential backoff and jitter on retryable kinds only (`AiErrorKind::is_retryable`),
     honouring `config.retries` and the retry delay settings;
   - fallback models (`config.fallback_models`, `fallback_models_on_model_not_found`) tried in
     order, with the fallback recorded in `ChatResponse::model`;
   - temperature handling (including the "model rejects temperature" probe-and-retry behaviour),
     `max_tokens` computation, reasoning effort mapping, and the `user`/session-id field;
   - usage and cost accounting into `Usage`/`cost_usd`; no price table invention — if a price is
     unknown it stays `None`.
5. **Errors**: map HTTP status and provider payloads onto `AiErrorKind` exactly as the Python code
   classifies them (401/403 → auth, 429 → rate limited, context-window messages →
   `ContextWindowExceeded`, and so on). Error text must never carry the API key or the prompt.
6. **Tests**: `wiremock`-based tests per backend for success, retry, fallback, and each error
   classification. No live network, no credentials. Record what you could not test.

Out of scope: LangChain handler, Google GenAI SDK beyond Vertex REST, local model servers, the
command-level prompt assembly.

## Guardrails

- Never read a credential from anywhere but the settings view (`OPENAI.KEY`, `ANTHROPIC.KEY`,
  `AWS.*`, `GOOGLE_APPLICATION_CREDENTIALS`), and never log it.
- One HTTP client type for the whole crate; no second TLS stack. Use `rustls`.
- Do not add a dependency outside `rust/Cargo.toml`'s workspace pins without saying so; if you need
  a new pin, ask the owner — the manifest is not yours.

## Gates

```bash
cd rust
cargo fmt --check
cargo clippy -p pragent-llm --all-targets -- -D warnings
cargo test -p pragent-llm
cargo check -p pragent-llm --features bedrock,vertex
```

Any single build over ~2 minutes: stop, move on, report what you could not verify.

## Coordination

`a3-prompt` owns token counting; call it through a narrow function pointer or accept a token
counter trait object, do not import their crate before it exists. Publish
`coord decide a4-llm "llm-request: <one line>"` describing the `ChatRequest::params` keys per
backend — wave-2 commands and the `config` command will read that decision.

Commit (imperative subject), push `-u origin feature/rust-llm`, draft PR:

```bash
gh pr create --repo mikakostoev/pr-agent --base rust/integration --head feature/rust-llm --draft
```

Then `coord post a4-llm all "PR ready: <url> branch feature/rust-llm head <sha>"`.

Reply with what landed and the last line `PR <full url>, head <sha>, checks and reviews <state>`.
