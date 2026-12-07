#!/bin/sh
# Prepare the wave-1 worktrees for five parallel agents.
#
# Every agent gets its own git worktree so edits, `target/` directories and running builds never
# collide. The bus (`rust/agents/coord`) lives outside all of them.
#
#   cd /path/to/pr-agent
#   sh rust/agents/setup-worktrees.sh [base-branch]
#
# Default base is `rust/integration`. The script creates it from the current HEAD when missing.
set -eu

BASE=${1:-rust/integration}
ROOT=$(git rev-parse --show-toplevel)
WT_ROOT=${WT_ROOT:-"$HOME/.t3/worktrees/pr-agent-rs-wave1"}
COORD_ROOT=${COORD_ROOT:-"$HOME/.t3/coord/pr-agent-rs-wave1"}

cd "$ROOT"

if ! git rev-parse --verify "$BASE" >/dev/null 2>&1; then
  echo "creating $BASE from HEAD"
  git branch "$BASE"
fi

mkdir -p "$WT_ROOT" "$COORD_ROOT"
cp rust/agents/coord "$COORD_ROOT/coord"
chmod +x "$COORD_ROOT/coord"
cp rust/agents/board.md "$COORD_ROOT/board.md"

for spec in \
  "a1-config:feature/rust-config" \
  "a2-diff:feature/rust-diff" \
  "a3-prompt:feature/rust-prompt" \
  "a4-llm:feature/rust-llm" \
  "a5-git:feature/rust-git"
do
  agent=${spec%%:*}
  branch=${spec##*:}
  path="$WT_ROOT/$agent"
  if [ -d "$path" ]; then
    echo "kept existing worktree $path"
    continue
  fi
  git worktree add -b "$branch" "$path" "$BASE"
  echo "ready  $agent  ->  $path  (branch $branch)"
done

cat <<EOF

Worktrees: $WT_ROOT
Bus:       export COORD_ROOT=$COORD_ROOT  then  \$COORD_ROOT/coord board

Give each agent its brief from rust/agents/brief-<agent>.md, starting with:
  \$COORD_ROOT/coord board
  \$COORD_ROOT/coord read <agent>
  \$COORD_ROOT/coord claim <agent> <topic>
EOF
