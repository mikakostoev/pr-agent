#!/bin/sh
# Start one headless coding agent per wave-1 worktree.
#
#   sh rust/agents/setup-worktrees.sh          # once
#   sh rust/agents/run-wave1.sh [agent ...]    # all five, or the named ones
#
# Logs and pids land in $LOG_DIR (default ~/.t3/logs/pr-agent-rs-wave1). Follow progress with
#   tail -f "$LOG_DIR"/a2-diff.log
# and check the bus with
#   COORD_ROOT=~/.t3/coord/pr-agent-rs-wave1 $COORD_ROOT/coord status
set -eu

WT_ROOT=${WT_ROOT:-"$HOME/.t3/worktrees/pr-agent-rs-wave1"}
COORD_ROOT=${COORD_ROOT:-"$HOME/.t3/coord/pr-agent-rs-wave1"}
LOG_DIR=${LOG_DIR:-"$HOME/.t3/logs/pr-agent-rs-wave1"}
THINKING=${THINKING:-high}

mkdir -p "$LOG_DIR"
export COORD_ROOT

ALL="a1-config a2-diff a3-prompt a4-llm a5-git"
AGENTS=${*:-$ALL}

for agent in $AGENTS; do
  worktree="$WT_ROOT/$agent"
  brief="$worktree/rust/agents/brief-$agent.md"
  log="$LOG_DIR/$agent.log"

  if [ ! -d "$worktree" ]; then
    echo "skip $agent: no worktree at $worktree (run setup-worktrees.sh)" >&2
    continue
  fi
  if [ ! -f "$brief" ]; then
    echo "skip $agent: no brief at $brief" >&2
    continue
  fi
  if [ -f "$LOG_DIR/$agent.pid" ] && kill -0 "$(cat "$LOG_DIR/$agent.pid")" 2>/dev/null; then
    echo "skip $agent: already running (pid $(cat "$LOG_DIR/$agent.pid"))"
    continue
  fi

  (
    cd "$worktree"
    nohup pi -p --approve --thinking "$THINKING" "$(cat "$brief")" >"$log" 2>&1 &
    echo $! >"$LOG_DIR/$agent.pid"
  )
  echo "started $agent (pid $(cat "$LOG_DIR/$agent.pid")) log $log"
done

echo
echo "bus: export COORD_ROOT=$COORD_ROOT && \$COORD_ROOT/coord status"
echo "logs: tail -f $LOG_DIR/a2-diff.log"
