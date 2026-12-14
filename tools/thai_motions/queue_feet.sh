#!/usr/bin/env bash
# Sequential G1-23 warm-start training on the four Thai-like test clips, then a
# 30-seed safety screen (ness + prince) of the last checkpoints of each run.
# Sim only. Writes only new run folders under runs/.
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"
Q=$REPO/runs/thai_pretrain_1214
mkdir -p "$Q"
S=$Q/status.md
INIT=$HOME/src/G1_choreo_balance-delay/runs/dance1_staged_g1_23_1213_2313/train/model_7200.pt
MJP=$HOME/mujoco_playground-g23
PG=$HOME/mujoco_playground/.venv/bin/python
TPY=$HOME/src/G1_choreo_balance-ready/.venv-tools/bin/python
ITERS=${ITERS:-1500}
export PYTHONPATH=$MJP MUJOCO_PLAYGROUND_LOCAL_DIR=$HOME/mujoco_playground/.local G1_VARIANT=23
note() { echo "- $(date +%T) $*" >> "$S"; }

screen_run() {  # $1 = run dir; one screen at a time, low priority, CPU only
  local run=$1 i d p extra sc
  exec 9>"$Q/screen.lock"; flock 9
  sc=""; for n in push_1x push_2x latency_rand_1_2 obs_noise clip_targets combined official_push_1x; do
    sc="$sc --set scenarios.$n.seeds=30"; done
  for i in $(ls "$run"/train/model_*.pt | sed -E 's/.*model_([0-9]+)\.pt$/\1/' | sort -n | tail -5 | sort -rn); do
    d=$run/screen/model_$i; mkdir -p "$d"
    ( cd "$MJP" && CUDA_VISIBLE_DEVICES= ROBOT=g1_23 nice -n 10 "$PG" "$REPO/pipeline/export_policy.py" \
        --motion="$run/ref.npz" --checkpoint="$run/train/model_$i.pt" --out_dir="$d/export" ) > "$d/export.log" 2>&1
    for p in ness prince; do
      if [[ $p == ness ]]; then extra=$sc; else extra="--episodes 30"; fi
      nice -n 10 "$TPY" tools/safety_check.py --robot g1_23 --onnx "$d/export/policy.onnx" --motion "$run/ref.npz" \
        --train_xml "$HOME/src/G1_choreo_balance-ready/runs/mjcf/g1_23_mjcf/g1_23_scene.xml" \
        --unitree_mujoco "$HOME/src/unitree_assets/unitree_mujoco" \
        --threshold_profile $p $extra --out_dir "$d/$p" > "$d/$p.log" 2>&1
      note "screen $(basename "$run") model_$i $p rc=$?"
    done
  done
}

while ! grep -q "queue finished" "$S"; do sleep 30; done
note "feet-termination rerun, FEET_Z_TERM=${FEET_Z_TERM:=0.12}"
export FEET_Z_TERM
for c in ${CLIPS:-single_leg}; do
  if nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -qi python; then
    note "GPU busy with another job, stopping queue before $c"; break; fi
  if (( $(date +%H%M | sed 's/^0*//') > 600 && $(date +%H%M | sed 's/^0*//') < 700 )) && [[ $(date +%d) == 15 ]]; then
    note "06:00 cutoff, not starting $c"; break; fi
  note "train start $c"
  env ROBOT=g1_23 MJP_DIR=$MJP PY=$PG TOOLS_PY=$TPY EXPORT=1 NWORLD=4096 CSV_FPS=50 BF16=0 SEED=0 \
      DR=delay,obsdelay,rate2,gains,mass,friction DR_DELAY_MAX_S=0.040 DR_OBS_DELAY_MAX_S=0.020 \
      PUSH_MULT=1.5 EVAL_MAX_S=0 SAVE_EVERY=100 \
      bash pipeline/new_clip.sh "$HOME/clips/thai_1214/thai_${c}_g1_23.csv" "$ITERS" "$INIT" > "$Q/${c}_feet.log" 2>&1
  rc=$?
  run=$(sed -n 's/^== run folder: //p' "$Q/${c}_feet.log" | head -1)
  note "train done $c rc=$rc run=$run"
  if [[ $rc == 0 && -d $run ]]; then
    ln -sfn "$run" "$Q/run_${c}_feet"
    screen_run "$run" &
  fi
done
wait
note "feet queue finished"
