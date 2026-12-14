#!/usr/bin/env bash
# eval_matrix_all.sh: matrix on the dance1 baseline and every finished Thai run.
cd "$(dirname "$0")/.."
B=$HOME/src/G1_choreo_balance-delay/runs
X=$HOME/src/G1_choreo_balance-ready/runs/mjcf/g1_23_mjcf/g1_23_scene.xml
em() {  # onnx ref name
  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= nice -n 10 "$HOME/src/G1_choreo_balance-ready/.venv-tools/bin/python" tools/eval_matrix.py \
    --train_xml "$X" --onnx "$1" --motion "$2" --workers "${WORKERS:-4}" --out_dir "runs/eval_matrix_1214/$3" >/dev/null && echo "done $3"
}
em $B/g1_push_1213/model_7200/export/policy.onnx $B/dance1_staged_g1_23_1213_2313/ref.npz dance1_7200
for r in runs/thai_pretrain_1214/run_*; do
  n=$(basename "$r"); [[ -f $r/export/policy.onnx ]] && em "$r/export/policy.onnx" "$r/ref.npz" "${n#run_}_final"
done
