#!/usr/bin/env bash
# new_clip.sh — new clip -> trained policy -> quick eval -> video, one command.
#
# Usage:
#   pipeline/new_clip.sh <clip.csv> [iters=500] [init_ckpt=""]
#
# Tunables (environment variables, all optional):
#   MJP_DIR      MuJoCo Playground checkout          (default ~/mujoco_playground)
#   PY           python of that checkout's venv      (default $MJP_DIR/.venv/bin/python)
#   DEVICE       cuda:0 | cpu                         (default cuda:0)
#   START_S/END_S/SPEED   clip slice + time-warp passed to prep_motion.py
#   NWORLD       training envs                        (default 4096)
#   SAVE_EVERY   checkpoint interval                  (default 100)
#   SEED         training seed                        (default 0)
#   NO_SE=1      train without state estimation (154 obs). Scratch only: it cannot
#                warm-start from the existing 160-obs checkpoints.
#   EXPORT=1     also export TorchScript/ONNX + deploy_spec.json
#   ROBOT        robots/<name>.yaml to use            (default g1_29)
#   FORCE=1      train even if the clip lint flags something
#   DR=robust    opt-in domain randomization (pipeline/dr.py): latency, kp/kd,
#                mass, joint friction, obs noise; or a comma list of parts.
#                Off by default -> old runs stay reproducible.
#   EVAL_DR      second quick eval under DR (push 0/1x): default = $DR when DR
#                is set; EVAL_DR=robust also for a nominal run (A/B); 0 = skip
#   PUSH_MULT    training push multiplier (as variants/pypush.sh), opt-in
#   EVAL_MAX_S   cap of the eval/render episode in s (default 20; 0 = whole
#                clip, e.g. a full song)
#   SEAMS        seams sidecar of a chained routine (default: <clip>.seams.json
#                next to the CSV if it exists) -> seam metrics in the report
#
# Why the venv python and not `uv run`: `uv run` may re-sync the environment
# against the lock file. The day before the event is the worst time for a
# silent dependency change, so we call the interpreter directly.
set -euo pipefail

# ---------------------------------------------------------------------------
# 0) Arguments, paths, run folder.
# ---------------------------------------------------------------------------
CLIP="$(realpath "$1")"
ITERS="${2:-500}"
INIT_CKPT="${3:-}"
[[ -n "$INIT_CKPT" ]] && INIT_CKPT="$(realpath "$INIT_CKPT")"

# train.py only loads --resume_path if the file exists; otherwise it trains from
# scratch WITHOUT an error. Fail here so a typo cannot silently become a
# scratch run that the timing log would still label "warm".
if [[ -n "$INIT_CKPT" && ! -f "$INIT_CKPT" ]]; then
  echo "!! checkpoint not found: $INIT_CKPT"; exit 1
fi
# NO_SE=1 builds a 154-wide actor input; every checkpoint trained with the
# default env is 160 wide, so loading it fails on a shape mismatch.
if [[ -n "$INIT_CKPT" && "${NO_SE:-0}" == 1 ]]; then
  echo "!! NO_SE=1 cannot warm-start from a 160-obs checkpoint."
  echo "   Train a NO_SE checkpoint from scratch first, then warm-start from it."
  exit 1
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
MJP_DIR="${MJP_DIR:-$HOME/mujoco_playground}"
PY="${PY:-$MJP_DIR/.venv/bin/python}"
DEVICE="${DEVICE:-cuda:0}"
NWORLD="${NWORLD:-4096}"
SAVE_EVERY="${SAVE_EVERY:-100}"
SEED="${SEED:-0}"
export ROBOT="${ROBOT:-g1_29}"   # read by prep_motion/benchmark/_sim/export
ENV_ID="$(cd "$REPO" && "$PY" -c "from robots import robot_config as r; print(r.load().env_id)")"
# Robot-specific Playground switches (e.g. G1_VARIANT=23), exported so the
# training subprocess imports the right robot. Fails if already set otherwise.
PG_ENV="$(cd "$REPO" && "$PY" -c "from robots import robot_config as r; c=r.load(); r.apply_playground_env(c); print(' '.join(f'{k}={v}' for k,v in c.playground_env.items()))")"
for kv in $PG_ENV; do export "$kv"; done

NAME="$(basename "$CLIP" .csv)"
RUN="$REPO/runs/${NAME}_$(date +%m%d_%H%M)"
mkdir -p "$RUN"
LOG="$RUN/pipeline.log"
exec > >(tee -a "$LOG") 2>&1   # everything below is also written to the log
echo "== run folder: $RUN"

# Which reward variant are we training? It lives on a git branch of the
# Playground checkout (ness-w1 = weight-only change), so record it with
# every run. A run without this line is a run you cannot explain later.
BRANCH="$(git -C "$MJP_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
COMMIT="$(git -C "$MJP_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "== playground branch=$BRANCH commit=$COMMIT device=$DEVICE robot=$ROBOT env=$ENV_ID playground_env=[$PG_ENV]"

# ---------------------------------------------------------------------------
# 1) Prepare + lint the clip (seconds). Exit code 2 = lint flagged something.
# ---------------------------------------------------------------------------
PREP_ARGS=(--input_csv="$CLIP" --out_dir="$RUN"
           --start_s="${START_S:-0}" --speed="${SPEED:-1.0}")
[[ -n "${END_S:-}" ]] && PREP_ARGS+=(--end_s="$END_S")
[[ "${FORCE:-0}" == 1 ]] && PREP_ARGS+=(--force)
( cd "$MJP_DIR" && "$PY" "$HERE/prep_motion.py" "${PREP_ARGS[@]}" ) || {
  echo "!! prep/lint failed; see $RUN/lint.json. Fix the slice or set FORCE=1."
  exit 2
}
REF="$RUN/ref.npz"
# Eval/render episode = clip length minus a small margin, capped at
# EVAL_MAX_S (default 20 s; 0 = no cap, for full-song tests).
EVAL_MAX_S="${EVAL_MAX_S:-20}"
EP_SECS="$("$PY" -c "import json;d=json.load(open('$RUN/lint.json'))['duration_s'];c=float('$EVAL_MAX_S') or 1e9;print(max(1.0,min(c,round(d-0.5,1))))")"

# Seams of a chained routine, mapped onto the robot timeline (slice + SPEED).
SEAMS="${SEAMS:-${CLIP%.csv}.seams.json}"
SEAM_ARGS=()
if [[ -f "$SEAMS" ]]; then
  "$PY" "$REPO/eval/seams.py" shift "$SEAMS" "$RUN/seams.json" \
      --start_s="${START_S:-0}" --speed="${SPEED:-1.0}" ${END_S:+--end_s="$END_S"}
  SEAM_ARGS=(--seams="$RUN/seams.json")
fi

# Domain randomization (opt-in). Validate the spec BEFORE any GPU time and
# keep a record of exactly what was randomized next to the checkpoint.
DR="${DR:-}"
DR_LABEL="$(cd "$HERE" && "$PY" -c "import dr,json,sys; c=dr.parse_spec('$DR'); json.dump(dr.describe(c), open('$RUN/dr.json','w'), indent=2); print(dr.label(c))")"
# pypush.sh's push x1.5 only applies to `-m train`; the DR launcher needs it
# explicitly, so keep pypush's default when it is the python in use.
if [[ "$DR_LABEL" != none && "$PY" == *pypush.sh && -z "${PUSH_MULT:-}" ]]; then
  export PUSH_MULT=1.5
fi
echo "== DR=$DR_LABEL PUSH_MULT=${PUSH_MULT:-} eval_episode=${EP_SECS}s seams=${SEAM_ARGS[*]:-none}"

# ---------------------------------------------------------------------------
# 2) Train (warm start if INIT_CKPT is given). Timed: this is THE number.
#    --resume_path loads actor + optimizer + iteration counter and resets the
#    critic (train.py does this on purpose: the old value function belongs to
#    the old motion).
# ---------------------------------------------------------------------------
ENV_OV="{\"trajectory_path\": \"$REF\""
[[ "${NO_SE:-0}" == 1 ]] && ENV_OV+=", \"has_state_estimation\": false"
ENV_OV+="}"
TRAIN_ARGS=(--env="$ENV_ID" --device="$DEVICE" --seed="$SEED"
            --logdir="$RUN/train"
            --env_overrides="$ENV_OV"
            --overrides="{\"max_iterations\": $ITERS, \"save_interval\": $SAVE_EVERY, \"nworld\": $NWORLD}")
[[ -n "$INIT_CKPT" ]] && TRAIN_ARGS+=(--resume_path="$INIT_CKPT")

# Plain Playground trainer unless DR/PUSH_MULT ask for our in-memory hooks.
TRAIN_LAUNCH=(-m mujoco_playground.rl.rsl_rl.train)
if [[ "$DR_LABEL" != none || -n "${PUSH_MULT:-}" ]]; then
  TRAIN_LAUNCH=("$HERE/train_hooks.py")
fi
t0=$(date +%s)
( cd "$MJP_DIR" && DR="$DR" "$PY" "${TRAIN_LAUNCH[@]}" "${TRAIN_ARGS[@]}" )
t1=$(date +%s)
TRAIN_S=$((t1 - t0))
echo "== train wall time: ${TRAIN_S}s for $ITERS iters"

# Low-pass / target clamp are part of the trained policy: every later step
# (eval, render, export) must apply them, read by benchmark._build_env and
# export_policy.py. Empty for every other run.
DR_CONTRACT="$(cd "$HERE" && "$PY" -c "import dr; print(','.join(dr.contract_of(dr.parse_spec('$DR'))))")"
export DR_CONTRACT
[[ -n "$DR_CONTRACT" ]] && echo "== policy contract (applied to eval/render/export): $DR_CONTRACT"

# Newest checkpoint = highest iteration number (warm starts continue the count).
CKPT="$(find "$RUN/train" -name 'model_*.pt' | sed -E 's/.*model_([0-9]+)\.pt$/\1 &/' \
        | sort -n | tail -1 | cut -d' ' -f2-)"
[[ -z "$CKPT" ]] && { echo "!! no checkpoint written"; exit 3; }
echo "== checkpoint: $CKPT"

# ---------------------------------------------------------------------------
# 3) Quick eval: small n, pushes 0/1/2x. A go/no-go signal, NOT the n=480
#    benchmark. GPU: 16 worlds x 4 = 64 episodes; CPU: 1 world x 5 = 5.
# ---------------------------------------------------------------------------
NO_SE_BENCH=""; [[ "${NO_SE:-0}" == 1 ]] && NO_SE_BENCH="--no_state_estimation"
if [[ "$DEVICE" == cuda* ]]; then
  EVAL_HW=(--impl=warp --device="$DEVICE" --nworld=16 --repeats=4)
else
  EVAL_HW=(--device=cpu --repeats=5)
fi
t2=$(date +%s)
( cd "$MJP_DIR" && "$PY" "$REPO/eval/benchmark.py" --motion="$REF" \
    --checkpoints="quick=$CKPT" --push_scales=0,1,2 \
    --episode_secs="$EP_SECS" "${EVAL_HW[@]}" ${NO_SE_BENCH:-} "${SEAM_ARGS[@]}" \
    --out_dir="$RUN/eval" )
# Second quick eval under the training DR: the sim-to-real margin. Pushes 0/1x
# only, to keep it short. A failure here must not kill the run.
EVAL_DR="${EVAL_DR:-$DR}"
if [[ -n "$EVAL_DR" && "$EVAL_DR" != 0 && "$EVAL_DR" != none ]]; then
  ( cd "$MJP_DIR" && "$PY" "$REPO/eval/benchmark.py" --motion="$REF" \
      --checkpoints="quick=$CKPT" --push_scales=0,1 --dr="$EVAL_DR" \
      --episode_secs="$EP_SECS" "${EVAL_HW[@]}" ${NO_SE_BENCH:-} \
      --out_dir="$RUN/eval_dr" ) || echo "!! DR eval failed; continuing"
fi
EVAL_S=$(( $(date +%s) - t2 ))

# ---------------------------------------------------------------------------
# 4) Video with training-level pushes: always have something to show.
#    Rendering failure must not kill the run, hence `|| true`.
# ---------------------------------------------------------------------------
( cd "$MJP_DIR" && MUJOCO_GL="${MUJOCO_GL:-egl}" "$PY" "$HERE/render_rollout.py" \
    --motion="$REF" --checkpoint="$CKPT" --out="$RUN/demo.mp4" \
    --episode_secs="$EP_SECS" --push_scale=1 --device=cpu ) || \
  echo "!! render failed (try MUJOCO_GL=osmesa); continuing"

# ---------------------------------------------------------------------------
# 5) Optional deploy export (TorchScript/ONNX + deploy_spec.json).
# ---------------------------------------------------------------------------
if [[ "${EXPORT:-0}" == 1 ]]; then
  EXP_ARGS=(--motion="$REF" --checkpoint="$CKPT" --out_dir="$RUN/export")
  [[ "${NO_SE:-0}" == 1 ]] && EXP_ARGS+=(--no_state_estimation)
  ( cd "$MJP_DIR" && "$PY" "$HERE/export_policy.py" "${EXP_ARGS[@]}" ) || \
    echo "!! export failed; see log"
fi

# ---------------------------------------------------------------------------
# 6) Auto report: <run>/report.md, one row in runs/timing_log.csv (the data
#    for "how many iterations can we afford" / "scratch or warm start"; new
#    columns are appended at the end, old rows stay valid) and one row in
#    runs/report_log.md.
# ---------------------------------------------------------------------------
"$PY" "$HERE/run_report.py" --run="$RUN" --meta \
  "when=$(date +%F_%T)" "host=$(hostname)" "clip=$NAME" "start_s=${START_S:-0}" \
  "end_s=${END_S:-}" "speed=${SPEED:-1.0}" "iters=$ITERS" "init=${INIT_CKPT:+warm}" \
  "branch=$BRANCH" "commit=$COMMIT" "device=$DEVICE" "nworld=$NWORLD" \
  "train_s=$TRAIN_S" "eval_s=$EVAL_S" "dr=$DR_LABEL" "push_mult=${PUSH_MULT:-}" \
  "eval_dr=${EVAL_DR:-}" "ep_secs=$EP_SECS" "robot=$ROBOT" || echo "!! report failed; see log"
echo "== done."
