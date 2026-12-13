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
#   MONITOR=0    turn off the GPU/CPU/RAM logger (default on: RUN/usage.csv,
#                one sample every MONITOR_EVERY=5 s, summary in usage_summary.json)
#   KIT_SPEC     organizer obs spec YAML (robots/kits/, see robots/kits/README.md).
#                Train/eval/render/export use its input layout (OBS_SPEC), and
#                with EXPORT=1 the kit's single-file ONNX is written + validated.
#   TOOLS_PY     python with onnx+onnxruntime (default $REPO/.venv-tools, else
#                ~/src/G1_choreo_balance/.venv-tools)
#   DR=robust    opt-in domain randomization (pipeline/dr.py): latency, kp/kd,
#                mass, joint friction, obs noise; or a comma list of parts.
#                Off by default -> old runs stay reproducible.
#   EVAL_DR      second quick eval under DR (push 0/1x): default = $DR when DR
#                is set; EVAL_DR=robust also for a nominal run (A/B); 0 = skip
#   PUSH_MULT    training push multiplier (as variants/pypush.sh), opt-in
#   EVAL_MAX_S   cap of the eval/render episode in s (default 20; 0 = whole
#                clip, e.g. a full song)
#   CLEAN        opt-in motion cleanup before prep (tools/motion_clean):
#                CLEAN=report -> $RUN/clean.json only (never stops the run);
#                CLEAN=smooth,speed,limits,slide -> trains on $RUN/clean.csv.
#                Do not add `trim` together with START_S/END_S or SEAMS (it
#                shifts the timeline). UNTESTED in a GPU run.
#   SEAMS        seams sidecar of a chained routine (default: <clip>.seams.json
#                next to the CSV if it exists) -> seam metrics in the report
#   CSV_FPS      frame rate of the CSV (default: sidecar "fps", else 30)
#   RETARGET     drop | ik (default drop). How a G1-29 CSV becomes a G1-23/R1
#                clip. drop = copy joints by name (missing waist/wrist joints
#                are just lost; torso tilts up to ~30 deg off on dance clips).
#                ik = tools/retarget/robot_ik.py whole-body IK on the target
#                robot (torso, feet, hands match the source). CPU, ~10 s per
#                2-min clip, cached in runs/retarget_cache/. No-op for g1_29.
#                IK tilts the pelvis more (it takes the missing waist pitch):
#                lint may flag tilted_root where drop did not. Compromise:
#   RETARGET_TORSO_BLEND  0..1 (default 1.0) share of the source torso
#                orientation the IK matches; 0.5 = half way from drop.
#   BF16=1       opt-in: bfloat16 autocast for the PPO update (train.py
#                --use_bfloat16; sim + rollout stay fp32). Measured 11 Dec on
#                g23 walk1: +11% steps/s at 4096 envs, +51% with NWORLD=16384.
#                No-op without a bf16 GPU.
#                !! NEVER with a warm start (3rd arg INIT_CKPT): GPU A/B 11 Dec
#                fine-tuning a trained policy with bf16 diverged on both seeds
#                (value loss 2.5e9 at iter 2, NaN, survival 0; fp32 = 1.000),
#                for only ~13% speed. See docs/gpu_tuning.md sec 6 (PR #4).
#                new_clip.sh refuses BF16=1 + INIT_CKPT unless BF16_FORCE=1.
#                Scratch-run quality is also unverified.
#   AUTO_RESUME=1  opt-in: if the trainer dies (CUDA error, OOM kill, NaN...),
#                restart it from the newest LOADABLE checkpoint of this run,
#                actor+critic+optimizer+iteration (pipeline/resume.py), up to
#                AUTO_RESUME_MAX=3 times, AUTO_RESUME_WAIT=60 s apart. Ctrl-C
#                (rc 130/143) is never retried. Off = old behaviour exactly.
#   RESUME_RUN=<run dir>  continue an unfinished run in place (after a reboot,
#                a killed terminal...): pipeline/resume_run.sh <run> sets this
#                and replays the run's saved settings (<run>/run.env). Prep is
#                skipped if ref.npz exists; training continues at the newest
#                checkpoint; eval/render/export/report run as usual.
#                tools/resume_unfinished.sh finds such runs (for @reboot cron).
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
# bf16 + warm start diverged in the 11 Dec GPU A/B (value loss 2.5e9, NaN,
# survival 0 on both seeds). Refuse it before any work is done.
if [[ "${BF16:-0}" == 1 && -n "$INIT_CKPT" && "${BF16_FORCE:-0}" != 1 ]]; then
  echo "!! BF16=1 with a warm start (INIT_CKPT) diverges: value loss 2.5e9 -> NaN,"
  echo "!! survival 0 in the 11 Dec A/B (docs/gpu_tuning.md sec 6). Drop BF16=1."
  echo "!! (BF16_FORCE=1 overrides, for experiments only)"
  exit 1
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
# DEVICE=cpu must not touch the GPU at all: warp/torch still opened a CUDA
# context in every step (11 Dec: CPU smokes slowed the night queue 0.87 -> 1.12
# s/iter). Hide the GPU unless the caller chose devices explicitly.
if [[ "$DEVICE" == cpu && -z "${CUDA_VISIBLE_DEVICES+x}" ]]; then
  export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu
  # NVIDIA's EGL also opens a GPU context for the demo render: use mesa's.
  MESA_EGL=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  if [[ -f "$MESA_EGL" && -z "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="$MESA_EGL"
  fi
fi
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
if [[ -n "${RESUME_RUN:-}" ]]; then
  # Continue an unfinished run in place (pipeline/resume_run.sh sets this).
  RUN="$(realpath "$RESUME_RUN")"
  [[ -f "$RUN/run.env" ]] || { echo "!! RESUME_RUN=$RUN has no run.env (started before auto-resume existed?)"; exit 1; }
else
  RUN="$REPO/runs/${NAME}_$(date +%m%d_%H%M)"
fi
mkdir -p "$RUN"
LOG="$RUN/pipeline.log"
exec > >(tee -a "$LOG") 2>&1   # everything below is also written to the log
echo "== run folder: $RUN${RESUME_RUN:+ (RESUMED $(date +%F_%T))}"
stamp() { echo "== $(date +%F_%T) [stage] $*"; }   # grep '\[stage\]' for timings

# One pipeline per run folder: a lock held for the whole script. A reboot
# releases it, so tools/resume_unfinished.sh can tell "crashed/rebooted" from
# "still running in another terminal".
exec {RUN_LOCK_FD}>"$RUN/.pipeline.lock"
flock -n "$RUN_LOCK_FD" || { echo "!! another new_clip.sh is running on $RUN"; exit 1; }

# Everything needed to replay this exact run after a reboot (resume_run.sh).
# Written once, at the first start; a resume never rewrites it. Only vars that
# are set are saved; OBS_SPEC/G1_VARIANT are derived again from KIT_SPEC/ROBOT.
if [[ -z "${RESUME_RUN:-}" ]]; then
  {
    echo "# written by new_clip.sh $(date +%F_%T); sourced by pipeline/resume_run.sh"
    printf 'RESUME_ARGS=(%q %q %q)\n' "$CLIP" "$ITERS" "$INIT_CKPT"
    printf 'RESUME_CWD=%q\n' "$PWD"   # relative KIT_SPEC/SEAMS resolve from here
    for v in MJP_DIR PY DEVICE NWORLD SAVE_EVERY SEED NO_SE EXPORT ROBOT FORCE MONITOR \
             MONITOR_EVERY KIT_SPEC TOOLS_PY DR EVAL_DR PUSH_MULT EVAL_MAX_S SEAMS \
             START_S END_S SPEED CSV_FPS CLEAN RETARGET RETARGET_TORSO_BLEND \
             AUTO_RESUME AUTO_RESUME_MAX AUTO_RESUME_WAIT BF16 BF16_FORCE \
             MUJOCO_GL PYTHONPATH MUJOCO_PLAYGROUND_LOCAL_DIR CUDA_VISIBLE_DEVICES; do
      [[ -n "${!v+x}" ]] && printf 'export %s=%q\n' "$v" "${!v}"
    done
  } > "$RUN/run.env"
fi
echo "training" > "$RUN/run_state"   # training -> trained -> done (resume_unfinished.sh)

# ---------------------------------------------------------------------------
# 0b) Organizer obs spec: compile it into the env's training layout. The
#     Playground task (branch ness-obsspec) reads OBS_SPEC when it builds the
#     env, in this process tree only (train, eval, render, export).
# ---------------------------------------------------------------------------
TOOLS_PY="${TOOLS_PY:-$REPO/.venv-tools/bin/python}"
[[ -x "$TOOLS_PY" ]] || TOOLS_PY="$HOME/src/G1_choreo_balance/.venv-tools/bin/python"
if [[ -n "${KIT_SPEC:-}" ]]; then
  KIT_SPEC="$(realpath "$KIT_SPEC")"; export KIT_SPEC
  if [[ "${NO_SE:-0}" == 1 ]]; then
    echo "!! KIT_SPEC decides the observations; unset NO_SE"; exit 1
  fi
  ( cd "$REPO" && "$PY" robots/obs_spec.py compile --spec="$KIT_SPEC" --robot="$ROBOT" \
      --out="$RUN/obs_spec_train.json" ) || { echo "!! KIT_SPEC does not compile"; exit 1; }
  cp "$KIT_SPEC" "$RUN/kit_spec.yaml"
  export OBS_SPEC="$RUN/obs_spec_train.json"
elif [[ -n "${OBS_SPEC:-}" ]]; then
  echo "!! OBS_SPEC is set without KIT_SPEC; unset it or set KIT_SPEC"; exit 1
fi
# Warm start across input layouts: a width change fails at load, but two
# layouts of the SAME width load silently and train on the wrong meaning
# (rehearsal 11 Dec: runbook job 2 warm-started a kit run without KIT_SPEC).
if [[ -n "$INIT_CKPT" ]]; then
  ( cd "$REPO" && "$PY" robots/obs_spec.py warmcheck "$INIT_CKPT" "${OBS_SPEC:-}" "$ROBOT" ) || exit 1
fi
stamp "start robot=$ROBOT kit=${KIT_SPEC:-none}"

# Usage logger (tools/usage_monitor.py, stdlib python, ~1 nvidia-smi call per
# sample). Runs for the whole pipeline; stopped + summarised on exit, even on
# failure. A missing nvidia-smi or python3 must never stop training.
MON_PID=""
if [[ "${MONITOR:-1}" == 1 ]] && command -v nvidia-smi >/dev/null && command -v python3 >/dev/null; then
  python3 "$REPO/tools/usage_monitor.py" --out "$RUN/usage.csv" \
      --interval "${MONITOR_EVERY:-5}" --quiet &
  MON_PID=$!
  stop_monitor() {
    [[ -n "$MON_PID" ]] || return 0
    kill "$MON_PID" 2>/dev/null || true; wait "$MON_PID" 2>/dev/null || true
    python3 "$REPO/tools/usage_monitor.py" --summary "$RUN/usage.csv" \
        --json "$RUN/usage_summary.json" >/dev/null 2>&1 || true
    MON_PID=""
  }
  trap stop_monitor EXIT
fi

# Which reward variant are we training? It lives on a git branch of the
# Playground checkout (ness-w1 = weight-only change), so record it with
# every run. A run without this line is a run you cannot explain later.
BRANCH="$(git -C "$MJP_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
COMMIT="$(git -C "$MJP_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "== playground branch=$BRANCH commit=$COMMIT device=$DEVICE robot=$ROBOT env=$ENV_ID playground_env=[$PG_ENV]"

# ---------------------------------------------------------------------------
# 0b) Optional IK retarget of a G1-29 clip to the target robot (CPU, seconds).
#     The cache key includes the clip's hash so an edited clip is redone.
# ---------------------------------------------------------------------------
RETARGET="${RETARGET:-drop}"
PREP_CSV="$CLIP"
if [[ "$RETARGET" == ik && "$ROBOT" != g1_29 ]]; then
  NCOL="$(head -1 "$CLIP" | awk -F, '{print NF}')"
  if [[ "$NCOL" == 36 ]]; then
    H="$(sha256sum "$CLIP" | cut -c1-10)"
    TB="${RETARGET_TORSO_BLEND:-1.0}"; export RETARGET_TORSO_BLEND="$TB"
    PREP_CSV="$REPO/runs/retarget_cache/$ROBOT/${NAME}_${H}_ik_tb${TB}.csv"
    if [[ ! -f "$PREP_CSV" ]]; then
      ( cd "$REPO" && CUDA_VISIBLE_DEVICES= "$PY" tools/retarget/robot_ik.py \
          --robot "$ROBOT" --in_csv "$CLIP" --out_csv "$PREP_CSV.tmp" ) \
        && mv "$PREP_CSV.tmp" "$PREP_CSV" || { echo "!! IK retarget failed"; exit 2; }
    fi
    echo "== retarget: ik ($PREP_CSV)"
  else
    echo "== retarget: ik requested but $CLIP has $NCOL columns (not a G1-29 CSV); using it as is"
  fi
elif [[ "$RETARGET" != drop && "$RETARGET" != ik ]]; then
  echo "!! RETARGET must be drop or ik, got '$RETARGET'"; exit 2
else
  echo "== retarget: $RETARGET$([[ "$ROBOT" == g1_29 ]] && echo ' (no-op for g1_29)')"
fi

# ---------------------------------------------------------------------------
# 1) Prepare + lint the clip (seconds). Exit code 2 = lint flagged something.
# ---------------------------------------------------------------------------
# Frame rate of the CSV: $CSV_FPS, else the "fps" of its seams sidecar (a
# blend tool may write 60 fps), else the robot config's (30). Without this a
# non-30 fps routine trained at the wrong speed and its seams were scored at
# the wrong seconds, silently.
SEAMS_SIDE="${SEAMS:-${CLIP%.csv}.seams.json}"
if [[ -z "${CSV_FPS:-}" && -f "$SEAMS_SIDE" ]]; then
  CSV_FPS="$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1],encoding='utf-8')).get('fps') or '')" "$SEAMS_SIDE")"
fi
SRC_CLIP="$CLIP"   # seams sidecar is looked up next to the ORIGINAL csv
# CLEAN runs on the clip as the target robot sees it (after RETARGET).
# It must also know the CSV rate (smooth/speed/slide are per second).
CLEAN_FPS=(); [[ -n "${CSV_FPS:-}" ]] && CLEAN_FPS=(--fps="$CSV_FPS")
if [[ -n "${CLEAN:-}" ]]; then
  if [[ "$CLEAN" == report ]]; then
    "$PY" "$REPO/tools/motion_clean/clean_motion.py" --robot="$ROBOT" --csv="$PREP_CSV" "${CLEAN_FPS[@]}" \
        --report="$RUN/clean.json" || echo "!! clean report: flags left (see $RUN/clean.json)"
  else
    "$PY" "$REPO/tools/motion_clean/clean_motion.py" --robot="$ROBOT" --csv="$PREP_CSV" "${CLEAN_FPS[@]}" \
        --fix="$CLEAN" --out="$RUN/clean.csv" --report="$RUN/clean.json" \
      || echo "!! clean: hard flags left after fixes (see $RUN/clean.json); lint decides"
    [[ -f "$RUN/clean.csv" ]] && PREP_CSV="$RUN/clean.csv"
  fi
fi
PREP_ARGS=(--input_csv="$PREP_CSV" --out_dir="$RUN"
           --start_s="${START_S:-0}" --speed="${SPEED:-1.0}")
[[ -n "${CSV_FPS:-}" ]] && { PREP_ARGS+=(--input_fps="$CSV_FPS"); echo "== CSV frame rate: $CSV_FPS fps"; }
[[ -n "${END_S:-}" ]] && PREP_ARGS+=(--end_s="$END_S")
[[ "${FORCE:-0}" == 1 ]] && PREP_ARGS+=(--force)
if [[ -n "${RESUME_RUN:-}" && -f "$RUN/ref.npz" && -f "$RUN/lint.json" ]]; then
  # The checkpoints were trained on THIS ref.npz; never regenerate it mid-run.
  echo "== resume: keeping existing $RUN/ref.npz (prep skipped)"
else
  ( cd "$MJP_DIR" && "$PY" "$HERE/prep_motion.py" "${PREP_ARGS[@]}" ) || {
    echo "!! prep/lint failed; see $RUN/lint.json. Fix the slice or set FORCE=1."
    exit 2
  }
fi
REF="$RUN/ref.npz"
# Eval/render episode = clip length minus a small margin, capped at
# EVAL_MAX_S (default 20 s; 0 = no cap, for full-song tests).
EVAL_MAX_S="${EVAL_MAX_S:-20}"
EP_SECS="$("$PY" -c "import json;d=json.load(open('$RUN/lint.json'))['duration_s'];c=float('$EVAL_MAX_S') or 1e9;print(max(1.0,min(c,round(d-0.5,1))))")"

# Seams of a chained routine, mapped onto the robot timeline (slice + SPEED).
SEAMS="${SEAMS:-${SRC_CLIP%.csv}.seams.json}"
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
train_args() {  # $1 = iterations to run, $2 = --resume_path ("" = scratch)
  TRAIN_ARGS=(--env="$ENV_ID" --device="$DEVICE" --seed="$SEED"
              --logdir="$RUN/train"
              --env_overrides="$ENV_OV"
              --overrides="{\"max_iterations\": $1, \"save_interval\": $SAVE_EVERY, \"nworld\": $NWORLD}")
  [[ -n "$2" ]] && TRAIN_ARGS+=(--resume_path="$2")
  [[ "${BF16:-0}" == 1 ]] && TRAIN_ARGS+=(--use_bfloat16)
  return 0
}

# Auto-resume bookkeeping (opt-in). START_ITER = the iteration counter we
# start from (0 scratch, the init checkpoint's for a warm start), stored once
# so a resume after reboot knows where the run is supposed to end.
RESUMING=0; [[ "${AUTO_RESUME:-0}" == 1 || -n "${RESUME_RUN:-}" ]] && RESUMING=1
# A resume goes through train_hooks.py, which bypasses pypush.sh's own patch:
# carry pypush's default x1.5 explicitly so the pushes stay the same.
if [[ "$RESUMING" == 1 && "$PY" == *pypush.sh && -z "${PUSH_MULT:-}" ]]; then
  export PUSH_MULT=1.5
fi
if [[ "$RESUMING" == 1 && ! -f "$RUN/start_iter" ]]; then
  if [[ -n "$INIT_CKPT" ]]; then
    ( cd "$MJP_DIR" && "$PY" "$HERE/resume.py" iter "$INIT_CKPT" ) > "$RUN/start_iter"
  else
    echo 0 > "$RUN/start_iter"
  fi
fi

if [[ "${BF16:-0}" == 1 && "$DEVICE" != cuda* ]]; then
  echo "== BF16=1 on DEVICE=$DEVICE: train.py only autocasts on a bf16 CUDA GPU -> no effect"
fi
if [[ "${BF16:-0}" == 1 && "${AUTO_RESUME:-0}" == 1 ]]; then
  echo "!! BF16=1 + AUTO_RESUME=1: a resume reloads a checkpoint, the case that"
  echo "!! diverged in the bf16 A/B. Check value loss after any resume."
fi
stamp "train start ($ITERS iters, $NWORLD envs${BF16:+, bf16=$BF16}${RESUME_RUN:+, resume})"
TRAIN_S=0; RESUMES=0
while :; do
  FROM="$INIT_CKPT"; LEFT="$ITERS"; FULL=0
  if [[ "$RESUMING" == 1 ]]; then
    # "<newest loadable ckpt of this run|-> <iterations still missing>"
    P=""; LEFT=""
    read -r P LEFT < <(cd "$MJP_DIR" && "$PY" "$HERE/resume.py" plan "$RUN" "$(cat "$RUN/start_iter")" "$ITERS") || true
    [[ "$LEFT" =~ ^[0-9]+$ ]] || { echo "!! pipeline/resume.py plan failed on $RUN"; exit 3; }
    if [[ "$P" != - ]]; then FROM="$P"; FULL=1; fi
    if [[ "$LEFT" == 0 ]]; then echo "== training already complete ($P)"; break; fi
    [[ "$FULL" == 1 ]] && echo "== resume from $FROM: $LEFT iterations left (critic kept)"
  fi
  train_args "$LEFT" "$FROM"
  # Plain Playground trainer unless DR/PUSH_MULT/full resume need our hooks.
  TRAIN_LAUNCH=(-m mujoco_playground.rl.rsl_rl.train)
  if [[ "$DR_LABEL" != none || -n "${PUSH_MULT:-}" || "$FULL" == 1 ]]; then
    TRAIN_LAUNCH=("$HERE/train_hooks.py")
  fi
  t0=$(date +%s); rc=0
  ( cd "$MJP_DIR" && DR="$DR" RESUME_FULL="$FULL" "$PY" "${TRAIN_LAUNCH[@]}" "${TRAIN_ARGS[@]}" ) || rc=$?
  TRAIN_S=$(( TRAIN_S + $(date +%s) - t0 ))
  [[ "$rc" == 0 ]] && break
  # Off by default: exactly the old behaviour (set -e would have exited here).
  if [[ "${AUTO_RESUME:-0}" != 1 || "$rc" == 130 || "$rc" == 143 ]]; then
    echo "!! trainer exited with rc=$rc"; exit "$rc"
  fi
  RESUMES=$((RESUMES + 1))
  if (( RESUMES > ${AUTO_RESUME_MAX:-3} )); then
    echo "!! trainer failed $RESUMES times (last rc=$rc); giving up. Resume later: pipeline/resume_run.sh $RUN"
    exit "$rc"
  fi
  echo "!! trainer exited rc=$rc; auto-resume $RESUMES/${AUTO_RESUME_MAX:-3} in ${AUTO_RESUME_WAIT:-60}s"
  sleep "${AUTO_RESUME_WAIT:-60}"
done
echo trained > "$RUN/run_state"
echo "== train wall time: ${TRAIN_S}s for $ITERS iters (this process; auto-resumes: $RESUMES)"
stamp "train done"

# Warm start across a policy contract change: an lpf-trained actor saw the
# FILTERED action as "last action"; dropping/adding lpf changes what that
# input means. Allowed (a fine-tune can adapt), but say it loudly.
if [[ -n "$INIT_CKPT" ]]; then
  ( cd "$HERE" && "$PY" - "$INIT_CKPT" "$DR" <<'PYEOF' ) || true
import sys, json, dr, export_policy as e
p = e.find_run_dr_json(sys.argv[1])
if p:
  old = dr.contract_of(dr.parse_spec(",".join(json.load(open(p)).get("components", []))))
  new = dr.contract_of(dr.parse_spec(sys.argv[2]))
  if old != new:
    print(f"!! WARNING: init checkpoint was trained with policy contract {','.join(old) or 'none'}"
          f" ({p}), this run uses {','.join(new) or 'none'}: the last-action input changes meaning")
PYEOF
fi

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
stamp "eval done"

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
  [[ -n "${KIT_SPEC:-}" ]] && EXP_ARGS+=(--kit_spec="$KIT_SPEC")
  # A failed export (parity 4, config mismatch 5, contract slice 6, ...) must
  # not leave a file that looks deliverable: mark the folder and do NOT build
  # the kit file from it (safety_check refuses a folder with this marker).
  EXPORT_RC=0
  ( cd "$MJP_DIR" && "$PY" "$HERE/export_policy.py" "${EXP_ARGS[@]}" ) || EXPORT_RC=$?
  if [[ "$EXPORT_RC" != 0 ]]; then
    mkdir -p "$RUN/export"
    echo "export_policy.py exit $EXPORT_RC at $(date +%F_%T); see pipeline.log." \
         "Do NOT ship anything from this folder." > "$RUN/export/EXPORT_FAILED.txt"
    echo "!! export FAILED (exit $EXPORT_RC); wrote $RUN/export/EXPORT_FAILED.txt, no deliverable"
  fi
  stamp "export done (rc=$EXPORT_RC)"
  if [[ -n "${KIT_SPEC:-}" && "$EXPORT_RC" == 0 ]]; then
    # The kit deliverable: trained net wrapped in the kit's I/O layout (one file).
    DELIV="$RUN/export/$(cd "$REPO" && "$PY" -c "from robots import obs_spec as o; print(o.load_plan('$KIT_SPEC', '$ROBOT').file_name)")"
    { "$TOOLS_PY" "$REPO/tools/onnx_io_adapter.py" --onnx="$RUN/export/policy_train_layout.onnx" \
        --spec="$KIT_SPEC" --robot="$ROBOT" --out="$DELIV" &&
      "$TOOLS_PY" "$REPO/tools/validate_onnx.py" --onnx="$DELIV" --spec="$KIT_SPEC" \
        --json="$RUN/export/validate.json"; } || echo "!! kit deliverable FAILED (adapter/validate); see log"
    stamp "kit deliverable $DELIV"
  fi
fi

# ---------------------------------------------------------------------------
# 6) Auto report: <run>/report.md, one row in runs/timing_log.csv (the data
#    for "how many iterations can we afford" / "scratch or warm start"; new
#    columns are appended at the end, old rows stay valid) and one row in
#    runs/report_log.md.
# ---------------------------------------------------------------------------
# Stop the usage logger first so usage_summary.json exists for the report.
if [[ -n "$MON_PID" ]]; then
  stop_monitor
  "$PY" -c "import json;s=json.load(open('$RUN/usage_summary.json'));g=lambda k,f:s.get(k,{}).get(f,'?');print(f\"== usage: gpu {g('gpu_util','mean')}% mean, vram max {g('vram_used_mb','max')} MB, power {g('power_w','mean')} W mean, temp max {g('temp_c','max')} C, power-capped {s.get('pct_time_pwr_cap','?')}%, thermal {s.get('pct_time_therm','?')}%, GPU shared {s.get('pct_time_shared_gpu','?')}%\")" || true
fi
"$PY" "$HERE/run_report.py" --run="$RUN" --meta \
  "when=$(date +%F_%T)" "host=$(hostname)" "clip=$NAME" "start_s=${START_S:-0}" \
  "end_s=${END_S:-}" "speed=${SPEED:-1.0}" "iters=$ITERS" "init=${INIT_CKPT:+warm}" \
  "branch=$BRANCH" "commit=$COMMIT" "device=$DEVICE" "nworld=$NWORLD" \
  "train_s=$TRAIN_S" "eval_s=$EVAL_S" "dr=$DR_LABEL" "push_mult=${PUSH_MULT:-}" \
  "eval_dr=${EVAL_DR:-}" "ep_secs=$EP_SECS" "robot=$ROBOT" "bf16=${BF16:-0}" "resumes=$RESUMES${RESUME_RUN:+ +run}" || echo "!! report failed; see log"
echo done > "$RUN/run_state"
echo "== done."
