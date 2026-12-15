#!/usr/bin/env bash
# Rest of queue_fix.sh with FEET_GAP_TERM. Takes over while single_leg_r3 trains.
# usage: queue_fix2.sh <pid of the running single_leg_r3 new_clip.sh>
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
tail --pid="$1" -f /dev/null
RUN=$(sed -n 's/^== run folder: //p' "$Q/single_leg_r3.log" | head -1)
note "train done single_leg_r3 run=$RUN"
[[ -f $RUN/export/policy.onnx ]] && { ln -sfn "$RUN" "$Q/run_single_leg_r3"; screen_run "$RUN" & }
run cross_leg_r3 cross_leg 1500 "$(ck cross_leg_r2)" FEET_XY_TERM=0.15 FEET_GAP_TERM=0.09
run cross_leg_r4 cross_leg 1500 "$(ck cross_leg_r3)" FEET_XY_TERM=0.15 FEET_GAP_TERM=0.05
run medley_r2 medley 2500 "$Q/run_medley_scratch/train/model_2200.pt" FEET_Z_TERM=0.12 FEET_XY_TERM=0.15 FEET_GAP_TERM=0.09
wait
note "fix queue finished"
