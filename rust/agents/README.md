# Wave-1 fan-out kit

Everything needed to run five coding agents in parallel on disjoint crates, with a shared message
bus and one integration point. The shapes are frozen in `rust/CONVENTIONS.md`; this directory only
holds the coordination artefacts.

## If you are the parent (integration owner)

```bash
cd /path/to/pr-agent
sh rust/agents/setup-worktrees.sh            # branches + worktrees + bus + board copy
gh repo fork The-PR-Agent/pr-agent --clone=false --remote=false   # once, for D7
git push -u <fork-remote> rust/integration                        # base branch in the fork
```

Then start one agent per worktree, giving each its brief verbatim:

| Agent | Worktree | Brief | Topics it claims |
|---|---|---|---|
| `a1-config` | `~/.t3/worktrees/pr-agent-rs-wave1/a1-config` | `brief-a1-config.md` | `settings-api`, `coercion-api` |
| `a2-diff` | `…/a2-diff` | `brief-a2-diff.md` | `diff-codec` |
| `a3-prompt` | `…/a3-prompt` | `brief-a3-prompt.md` | `prompt-render`, `token-count`, `yaml-repair` |
| `a4-llm` | `…/a4-llm` | `brief-a4-llm.md` | `llm-request` |
| `a5-git` | `…/a5-git` | `brief-a5-git.md` | `provider-trait` |

Five is the ceiling on an eight-core machine: the nine-agent experiment in the fanout playbook
pushed load average to 16.45 and everything slowed down. Rust builds are heavier than that
experiment's, so do not raise it.

## If you are an agent

Your first three commands are in your brief. Do not start with code.

```bash
export COORD_ROOT=~/.t3/coord/pr-agent-rs-wave1
$COORD_ROOT/coord board
$COORD_ROOT/coord read <agent>
$COORD_ROOT/coord claim <agent> <topic>
```

## Parent duties after the wave

1. Merge all five branches into `rust/integration` yourself — not via PR merge, and not on an
   agent's word.
2. Regenerate `Cargo.lock` once (`cargo update -w`), then run the full gate from
   `rust/CONVENTIONS.md`.
3. Re-run `cargo xtask parity` and diff the fixtures; a fixture change without a Python change is a
   port bug.
4. Read every PR's file list and confirm it matches the ownership table above.
5. Fix small cross-cutting findings yourself on the owning branch; do not spawn an agent for a
   two-line fix.
6. Report deviations: what was not ported, what was not compiled, what was not verified.

## Without an agent runner

The kit is runner-agnostic: any process that can open a shell in a worktree and read a brief works.
If no runner is available, the same briefs work as a checklist for a single implementer — process
them in dependency order (`a1-config`, `a2-diff`, `a3-prompt`, `a4-llm`, `a5-git`), one commit per
crate, merging into `rust/integration` as each gate goes green.
