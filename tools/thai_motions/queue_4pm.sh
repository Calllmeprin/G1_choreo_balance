#!/usr/bin/env bash
# Extra afternoon queue (training ends before 16:00).
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"
Q=$REPO/runs/thai_pretrain_1214
S=$Q/status.md
# shellcheck disable=SC1090
source <(sed -n '/^MJP=/,/^note()/p; /^screen_run()/,/^}/p' tools/thai_motions/queue.sh)

run() {  # $1 tag, $2 clip name, $3 iters, $4 init ckpt ("" = scratch), rest = extra env
  local tag=$1 clip=$2 iters=$3 init=$4; shift 4
  note "train start $tag"
  env ROBOT=g1_23 MJP_DIR=$MJP PY=$PG TOOLS_PY=$TPY EXPORT=1 NWORLD=4096 CSV_FPS=50 BF16=0 SEED=0 \
      DR=delay,obsdelay,rate2,gains,mass,friction DR_DELAY_MAX_S=0.040 DR_OBS_DELAY_MAX_S=0.020 \
      PUSH_MULT=1.5 EVAL_MAX_S=40 SAVE_EVERY=100 "$@" \
      bash pipeline/new_clip.sh "$HOME/clips/thai_1214/thai_${clip}_g1_23.csv" "$iters" $init > "$Q/$tag.log" 2>&1
  local rc=$?
  RUN=$(sed -n 's/^== run folder: //p' "$Q/$tag.log" | head -1)
  note "train done $tag rc=$rc run=$RUN"
  [[ $rc == 0 && -d $RUN ]] || return 1
  ln -sfn "$RUN" "$Q/run_$tag"
  screen_run "$RUN" &
}

ck() {  # newest checkpoint of the run behind link run_$1
  ls "$Q/run_$1"/train/model_*.pt | sed -E 's/.*model_([0-9]+)\.pt$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2
}
before() { (( 10#$(date +%H%M) < $1 )); }

until grep -q "train done cross_leg" "$S"; do sleep 30; done
# (A, B) second round from each clip's own policy, more time on slippery floors
before 1430 && run deep_knee_r2 deep_knee 1500 "$(ck deep_knee)" DR_FOOT_FRICTION=0.2,0.7
s=single_leg; [[ -f $Q/run_single_leg_feet/export/policy.onnx ]] && s=single_leg_feet
before 1500 && run single_leg_r2 single_leg 1500 "$(ck $s)" DR_FOOT_FRICTION=0.2,0.7 FEET_Z_TERM=0.12
# (C) from scratch on all five clips chained: no LAFAN1 lineage, scratch timing
before 1515 && run medley_scratch medley 2500 ""
wait
note "4pm queue finished"
