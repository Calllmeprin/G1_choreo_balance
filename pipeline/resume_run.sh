#!/usr/bin/env bash
# resume_run.sh — continue an unfinished pipeline/new_clip.sh run in place.
#
#   pipeline/resume_run.sh runs/<run>            # replays <run>/run.env
#   AUTO_RESUME=1 pipeline/resume_run.sh runs/<run>   # only AUTO_RESUME* can be overridden
#
# Replays the exact settings of the first start (<run>/run.env, written by
# new_clip.sh), then runs new_clip.sh with RESUME_RUN=<run>: training goes on
# from the newest loadable checkpoint (actor+critic+optimizer+iteration), and
# eval/render/export/report run as usual. Safe to run twice: a lock in the run
# folder refuses a second pipeline on the same run.
#
set -euo pipefail
RUN="$(realpath "${1:?usage: resume_run.sh <run dir>}")"
[[ -f "$RUN/run.env" ]] || { echo "!! $RUN/run.env missing: run not started by an auto-resume-aware new_clip.sh"; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# run.env is authoritative: every pipeline variable is first UNSET, so a
# leftover `export KIT_SPEC=...` in this terminal cannot leak into a run that
# was started without it. Only AUTO_RESUME* may be overridden by the caller.
# Keep this list in sync with the run.env writer in new_clip.sh.
KEEP_AR="${AUTO_RESUME-}"; KEEP_ARM="${AUTO_RESUME_MAX-}"; KEEP_ARW="${AUTO_RESUME_WAIT-}"
for v in MJP_DIR PY DEVICE NWORLD SAVE_EVERY SEED NO_SE EXPORT ROBOT FORCE MONITOR \
         MONITOR_EVERY KIT_SPEC TOOLS_PY DR EVAL_DR PUSH_MULT EVAL_MAX_S SEAMS \
         START_S END_S SPEED AUTO_RESUME AUTO_RESUME_MAX AUTO_RESUME_WAIT BF16 BF16_FORCE \
         MUJOCO_GL PYTHONPATH MUJOCO_PLAYGROUND_LOCAL_DIR CUDA_VISIBLE_DEVICES \
         OBS_SPEC RESUME_RUN G1_VARIANT; do
  unset "$v"
done
# shellcheck disable=SC1091
source "$RUN/run.env"
[[ -n "$KEEP_AR" ]] && export AUTO_RESUME="$KEEP_AR"
[[ -n "$KEEP_ARM" ]] && export AUTO_RESUME_MAX="$KEEP_ARM"
[[ -n "$KEEP_ARW" ]] && export AUTO_RESUME_WAIT="$KEEP_ARW"

cd "$RESUME_CWD"
echo "== resume_run: $RUN (state: $(cat "$RUN/run_state" 2>/dev/null || echo ?))"
RESUME_RUN="$RUN" exec "$HERE/new_clip.sh" "${RESUME_ARGS[@]}"
