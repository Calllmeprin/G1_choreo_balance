#!/usr/bin/env bash
# Day queue of 15 Dec, until 10:30. Does ending episodes on foot error make the
# guessed-layout policies move their feet? Same seed/clip as assumed80_{A,B}_3000.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# shellcheck disable=SC1090
source <(sed -n '/^REPO=/,/^CLIPS=/p' tools/thai_motions/queue_night.sh | sed 's|^REPO=.*|REPO=$PWD|')
CUT=$(date -d "2026-12-15 10:30" +%s)
X=$HOME/src/G1_choreo_balance-ready/runs/mjcf/g1_23_mjcf/g1_23_scene.xml
pose() {  # CPU; writes survival is in report.md, reach here
  [[ -e $Q/run_$1 ]] && note "pose $1: $(CUDA_VISIBLE_DEVICES= "$TPY" tools/thai_motions/pose_check.py "$Q/run_$1/ref.npz" "$Q/run_$1/export/policy_train_layout.onnx" "$X" 2>&1 | tail -1)"
}
run assumed80_B_feet B "$DANCE" 3000 "" FEET_Z_TERM=0.12 FEET_XY_TERM=0.15; pose assumed80_B_feet
run assumed80_B_deep_knee B "$CLIPS/thai_deep_knee_g1_23.csv" 2500 "" FEET_Z_TERM=0.12 FEET_XY_TERM=0.15; pose assumed80_B_deep_knee
note "day queue finished"
