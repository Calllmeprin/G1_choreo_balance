#!/usr/bin/env bash
# Three foot-gap clips, after queue_fix2.sh has trained medley_r2.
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
INIT=$(sed -n 's/^INIT=//p' tools/thai_motions/queue.sh); INIT=${INIT/\$HOME/$HOME}
[[ -f $INIT ]] || { note "init checkpoint missing: $INIT"; exit 1; }
until grep -qE "train done medley_r2|fix queue finished" "$S"; do sleep 30; done
for n in step_tap kick_back quick_feet; do
  run "$n" "$n" 1500 "$INIT" FEET_Z_TERM=0.12 FEET_XY_TERM=0.15
done
wait
note "gap queue finished"
