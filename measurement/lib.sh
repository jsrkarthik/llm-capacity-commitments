#!/usr/bin/env bash
# Shared helpers for the scripts that run ON the GPU machine. Sourced by the others, never run.
set -euo pipefail

E1="$HOME/e1"
LABEL="${E1_LABEL:?E1_LABEL is not set; run these through aws/21_remote.sh}"
MODEL="${E1_MODEL:-meta-llama/Llama-3.1-8B}"
OUT="$E1/out/$LABEL"
JOBS="$E1/jobs"
VENV="$E1/venv"
MEASURE="$E1/v2_measure.py"
CHECK="$E1/v2_check.py"
# What this package runs (set when the package was built; the same on every machine it launches).
RUN_NAME="H1"
PLAN_FILE="$E1/plans/main_${RUN_NAME}_$LABEL.json"
MAX_LEN=131072            # --max-model-len
PREFIX_EXPECT="off"       # what the server must report about prefix caching: off | ON
EXTRA_ARGS=()           # extra arguments for the measurement client
mkdir -p "$OUT" "$JOBS"
export PATH="$HOME/.local/bin:$PATH"

say()  { printf '%s\n' "$*"; }
stop() { printf 'STOP: %s\n' "$1" >&2; exit "${2:-1}"; }

venv_on() {
  [ -f "$VENV/bin/activate" ] || stop "vLLM is not installed yet: run 02_install.sh and wait for JOB install: OK"
  # shellcheck source=/dev/null
  . "$VENV/bin/activate"
}

# Long work runs as a detached "job" that survives the SSH session.
# job_state <name>  ->  NONE | RUNNING | OK | FAILED <code> | DIED
job_state() {
  if [ -f "$JOBS/$1.rc" ]; then
    rc="$(cat "$JOBS/$1.rc")"
    if [ "$rc" = "0" ]; then echo OK; else echo "FAILED $rc"; fi
  elif [ -f "$JOBS/$1.pid" ]; then
    if kill -0 "$(cat "$JOBS/$1.pid")" 2>/dev/null; then echo RUNNING; else echo DIED; fi
  else
    echo NONE
  fi
}

# job_start <name> <command...>
job_start() {
  name="$1"; shift
  [ "$(job_state "$name")" != "RUNNING" ] || stop "job '$name' is already running"
  rm -f "$JOBS/$name.rc" "$JOBS/$name.pid"
  nohup setsid bash "$E1/remote/_job.sh" "$name" "$@" > /dev/null 2>&1 < /dev/null &
  i=0
  while [ ! -f "$JOBS/$name.pid" ] && [ "$i" -lt 50 ]; do sleep 0.1; i=$((i + 1)); done
  say "started job '$name' (log: $JOBS/$name.log)"
}

# Minutes left before the machine turns itself off, or "unknown".
minutes_left() {
  f=/run/systemd/shutdown/scheduled
  if [ -f "$f" ]; then
    usec="$(sed -n 's/^USEC=//p' "$f")"
    if [ -n "$usec" ]; then echo $(( usec / 1000000 / 60 - $(date +%s) / 60 )); return; fi
  fi
  echo unknown
}
