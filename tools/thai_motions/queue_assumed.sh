#!/usr/bin/env bash
# From-scratch dance1 policies on GUESSED organizer layouts (robots/kits/assumed).
# NOT the organizers' spec, never submit. usage: queue_assumed.sh <iters> <A|B>...
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"
Q=$REPO/runs/thai_pretrain_1214
S=$Q/status.md
# shellcheck disable=SC1090
source <(sed -n '/^MJP=/,/^note()/p' tools/thai_motions/queue.sh)
iters=$1; shift
for v in "$@"; do
  note "train start assumed80_$v ($iters)"
  env ROBOT=g1_23 MJP_DIR=$HOME/mujoco_playground-obsspec PYTHONPATH=$HOME/mujoco_playground-obsspec MUJOCO_PLAYGROUND_LOCAL_DIR=$HOME/mujoco_playground/.local \
      PY=$PG TOOLS_PY=$TPY KIT_SPEC=$REPO/robots/kits/assumed/assumed80_$v.yaml \
      EXPORT=1 NWORLD=4096 CSV_FPS=50 BF16=0 SEED=9 SAVE_EVERY=100 EVAL_MAX_S=${EVAL_MAX_S:-0} \
      DR=delay,obsdelay,rate2,gains,mass,friction DR_DELAY_MAX_S=0.040 DR_OBS_DELAY_MAX_S=0.020 PUSH_MULT=1.5 \
      bash pipeline/new_clip.sh "$HOME/clips/dance1_staged/dance1_staged_g1_23.csv" "$iters" > "$Q/assumed80_${v}_$iters.log" 2>&1
  rc=$?
  RUN=$(sed -n 's/^== run folder: //p' "$Q/assumed80_${v}_$iters.log" | head -1)
  note "train done assumed80_$v ($iters) rc=$rc run=$RUN"
  [[ $rc == 0 && -d $RUN ]] && ln -sfn "$RUN" "$Q/run_assumed80_${v}_$iters"
done
note "assumed queue finished ($iters)"
