#!/usr/bin/env bash
# Night queue of 15 Dec, after queue_assumed.sh 3000 A B. No training past 06:00
# (owner's stop time 06:45; the rest is checks, docs and backup).
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"
Q=$REPO/runs/thai_pretrain_1214
S=$Q/status.md
# shellcheck disable=SC1090
source <(sed -n '/^MJP=/,/^note()/p' tools/thai_motions/queue.sh)
CUT=$(date -d "2026-12-15 06:00" +%s)

ck() {  # newest checkpoint of the run behind link run_$1
  ls "$Q/run_$1"/train/model_*.pt | sed -E 's/.*model_([0-9]+)\.pt$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2
}
keep() {  # backup the newest checkpoint + export of run_$1
  [[ -e $Q/run_$1 ]] || return 0
  local d=$HOME/backup_thai_1214/$1; mkdir -p "$d"
  cp -r --update=none "$Q/run_$1/train/model_$(ck "$1").pt" "$Q/run_$1/report.md" "$Q/run_$1/export" "$d/"
}
run() {  # $1 tag, $2 layout A|B|"" (130), $3 csv, $4 iters, $5 init ckpt ("" = scratch), rest = env
  local tag=$1 v=$2 csv=$3 iters=$4 init=$5; shift 5
  (( CUT - $(date +%s) > iters * 6 / 5 + 300 )) || { note "not enough time, skipping $tag"; return 0; }
  local pg=$HOME/mujoco_playground-g23 kit=()
  [[ -n $v ]] && { pg=$HOME/mujoco_playground-obsspec; kit=(KIT_SPEC=$REPO/robots/kits/assumed/assumed80_$v.yaml); }
  note "train start $tag"
  timeout -k 30 $(( CUT - $(date +%s) )) \
  env ROBOT=g1_23 MJP_DIR=$pg PYTHONPATH=$pg MUJOCO_PLAYGROUND_LOCAL_DIR=$HOME/mujoco_playground/.local \
      PY=$PG TOOLS_PY=$TPY "${kit[@]}" EXPORT=1 NWORLD=4096 CSV_FPS=50 BF16=0 SEED=9 SAVE_EVERY=100 EVAL_MAX_S=0 \
      DR=delay,obsdelay,rate2,gains,mass,friction DR_DELAY_MAX_S=0.040 DR_OBS_DELAY_MAX_S=0.020 PUSH_MULT=1.5 "$@" \
      bash pipeline/new_clip.sh "$csv" "$iters" $init > "$Q/$tag.log" 2>&1
  local rc=$?
  RUN=$(sed -n 's/^== run folder: //p' "$Q/$tag.log" | head -1)
  note "train done $tag rc=$rc run=$RUN"
  [[ $rc == 0 && -d $RUN ]] && { ln -sfn "$RUN" "$Q/run_$tag"; keep "$tag"; }
}
DANCE=$HOME/clips/dance1_staged/dance1_staged_g1_23.csv
CLIPS=$HOME/clips/thai_1214

until grep -q "assumed queue finished (3000)" "$S"; do sleep 60; done
keep assumed80_A_3000; keep assumed80_B_3000
s2x=$(sed -n '/^## Nominal/,$p' "$Q/run_assumed80_A_3000/report.md" | awk -F'|' '$2 ~ /2x/ {print $3+0; exit}')
note "assumed80_A 2x survival: ${s2x:-unknown}"
if [[ -e $Q/run_assumed80_A_3000 ]] && awk -v s="${s2x:-0}" 'BEGIN{exit !(s < 0.95)}'; then
  run assumed80_A_6000 A "$DANCE" 3000 "$(ck assumed80_A_3000)" RESUME_FULL=1
fi
run assumed80_A_medley A "$CLIPS/thai_medley_g1_23.csv" 3000 "" FEET_Z_TERM=0.12 FEET_XY_TERM=0.15
# Owner-approved swap (00:17): no step_tap / kick_back round 2.
run assumed80_A_generalist A "$CLIPS/thai_generalist_g1_23.csv" 3000 "" FEET_Z_TERM=0.12 FEET_XY_TERM=0.15
# latency margin: fine-tune the best dance1 assumed80 model with delay up to 50 ms
s2x() { sed -n '/^## Nominal/,$p' "$Q/run_$1/report.md" 2>/dev/null | awk -F'|' '$2 ~ /2x/ {print $3+0; exit}'; }
best=$(for t in assumed80_A_3000 assumed80_A_6000 assumed80_B_3000; do [[ -e $Q/run_$t ]] && echo "$(s2x "$t") $t"; done | sort -g | tail -1 | cut -d' ' -f2)
if [[ -n $best ]]; then
  v=${best#assumed80_}; v=${v%%_*}
  note "latency fine-tune starts from $best"
  run assumed80_${v}_latency "$v" "$DANCE" 1500 "$(ck "$best")" RESUME_FULL=1 DR_DELAY_MAX_S=0.050
  X=$HOME/src/G1_choreo_balance-ready/runs/mjcf/g1_23_mjcf/g1_23_scene.xml
  for t in "$best" "assumed80_${v}_latency"; do
    [[ -e $Q/run_$t ]] && { echo "== $t"; CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 "$TPY" tools/thai_motions/latency_sweep.py "$Q/run_$t" "$X"; } >> "$Q/latency_sweep.txt" 2>&1 &
  done
fi
# does adapt_obs_ckpt.py help? compare with assumed80_B (scratch) at 1500 iters
run assumed80_B_warm B "$DANCE" 1500 "$Q/warm/model_7200_as_assumed80_B.pt"
run assumed80_B_medley B "$CLIPS/thai_medley_g1_23.csv" 3000 "" FEET_Z_TERM=0.12 FEET_XY_TERM=0.15
wait
note "night queue finished"
