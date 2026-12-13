#!/usr/bin/env bash
# resume_unfinished.sh — find new_clip.sh runs that died (reboot, crash) and
# resume them ONE AT A TIME (one GPU job at a time on NUBNIB).
#
#   tools/resume_unfinished.sh            # list only (dry run, default)
#   tools/resume_unfinished.sh --go       # resume them, oldest first
#   tools/resume_unfinished.sh --go --wait-gpu   # first wait until no other
#                                         # process uses the GPU (night queues)
#
# "Unfinished" = <run>/run_state is not "done" AND nobody holds
# <run>/.pipeline.lock (a running new_clip.sh holds it; a reboot frees it).
# Runs started before auto-resume existed have no run.env and are skipped.
#
# Opt-in reboot hook (NOT installed by anything; add it yourself):
#   crontab -e  ->
#   @reboot sleep 120 && cd $HOME/src/<worktree> && tools/resume_unfinished.sh --go --wait-gpu >> runs/resume_unfinished.log 2>&1
# Queue scripts (runs/*.sh) are NOT resumed by this: only new_clip.sh runs.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GO=0; WAIT_GPU=0; ROOT="$REPO/runs"
for a in "$@"; do
  case "$a" in
    --go) GO=1 ;; --wait-gpu) WAIT_GPU=1 ;;
    --runs=*) ROOT="${a#--runs=}" ;;
    *) echo "unknown arg $a"; exit 2 ;;
  esac
done

found=()
# Oldest first (run folders end in _MMDD_HHMM; sort by mtime of run.env).
while IFS= read -r envf; do
  run="$(dirname "$envf")"
  state="$(cat "$run/run_state" 2>/dev/null || echo '?')"
  [[ "$state" == done ]] && continue
  # Lock test: if we can take the lock, nobody is running this run.
  if ! flock -n "$run/.pipeline.lock" true 2>/dev/null; then
    echo "   running   $run"; continue
  fi
  echo "-> UNFINISHED ($state)  $run"
  found+=("$run")
done < <(find "$ROOT" -maxdepth 2 -name run.env -printf '%T@ %p\n' 2>/dev/null | sort -n | cut -d' ' -f2-)

(( ${#found[@]} )) || { echo "== nothing to resume under $ROOT"; exit 0; }
[[ "$GO" == 1 ]] || { echo "== dry run; add --go to resume ${#found[@]} run(s)"; exit 0; }

gpu_busy() {  # any compute process on the GPU?
  command -v nvidia-smi >/dev/null || return 1
  [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]]
}
rc_all=0
for run in "${found[@]}"; do
  if [[ "$WAIT_GPU" == 1 ]]; then
    while gpu_busy; do echo "   $(date +%T) GPU busy, waiting 60 s"; sleep 60; done
  fi
  echo "== $(date +%F_%T) resume $run"
  "$REPO/pipeline/resume_run.sh" "$run" || { rc=$?; echo "!! resume failed rc=$rc: $run"; rc_all=$rc; }
done
exit "$rc_all"
