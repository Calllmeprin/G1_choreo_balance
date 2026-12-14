#!/usr/bin/env bash
# Night queue of 15 Dec, after queue_assumed.sh 3000 A B. Nothing starts after
# 05:30 and every run is cut at 06:35 (owner's stop time 06:45).
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"
Q=$REPO/runs/thai_pretrain_1214
S=$Q/status.md
# shellcheck disable=SC1090
source <(sed -n '/^MJP=/,/^note()/p' tools/thai_motions/queue.sh)
LAST_START=$(date -d "2026-12-15 05:30" +%s)
CUT=$(date -d "2026-12-15 06:35" +%s)

ck() {  # newest checkpoint of the run behind link run_$1
  ls "$Q/run_$1"/train/model_*.pt | sed -E 's/.*model_([0-9]+)\.pt$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2
}
run() {  # $1 tag, $2 layout A|B, $3 csv, $4 iters, $5 init ckpt ("" = scratch)
  local tag=$1 v=$2 csv=$3 iters=$4 init=${5:-}
  (( $(date +%s) < LAST_START )) || { note "too late, not starting $tag"; return 0; }
  note "train start $tag"
  timeout -k 30 $(( CUT - $(date +%s) )) \
  env ROBOT=g1_23 MJP_DIR=$HOME/mujoco_playground-obsspec PYTHONPATH=$HOME/mujoco_playground-obsspec \
      MUJOCO_PLAYGROUND_LOCAL_DIR=$HOME/mujoco_playground/.local PY=$PG TOOLS_PY=$TPY \
      KIT_SPEC=$REPO/robots/kits/assumed/assumed80_$v.yaml RESUME_FULL=1 \
      EXPORT=1 NWORLD=4096 CSV_FPS=50 BF16=0 SEED=9 SAVE_EVERY=100 EVAL_MAX_S=0 \
      DR=delay,obsdelay,rate2,gains,mass,friction DR_DELAY_MAX_S=0.040 DR_OBS_DELAY_MAX_S=0.020 PUSH_MULT=1.5 \
      bash pipeline/new_clip.sh "$csv" "$iters" $init > "$Q/$tag.log" 2>&1
  local rc=$?
  RUN=$(sed -n 's/^== run folder: //p' "$Q/$tag.log" | head -1)
  note "train done $tag rc=$rc run=$RUN"
  [[ $rc == 0 && -d $RUN ]] && ln -sfn "$RUN" "$Q/run_$tag"
}
DANCE=$HOME/clips/dance1_staged/dance1_staged_g1_23.csv
MEDLEY=$HOME/clips/thai_1214/thai_medley_g1_23.csv

until grep -q "assumed queue finished (3000)" "$S"; do sleep 60; done
[[ -e $Q/run_assumed80_A_3000 ]] && run assumed80_A_6000 A "$DANCE" 3000 "$(ck assumed80_A_3000)"
[[ -e $Q/run_assumed80_B_3000 ]] && run assumed80_B_6000 B "$DANCE" 3000 "$(ck assumed80_B_3000)"
run assumed80_B_medley B "$MEDLEY" 3000
run assumed80_A_medley A "$MEDLEY" 3000
note "night queue finished"
