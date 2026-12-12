#!/usr/bin/env bash
# Make throw-away venvs with OLDER onnxruntime versions for
# tools/onnx_compliance.py --old_ort <venv>/bin/python. Does not touch any
# project venv. Needs uv (~/.local/bin/uv) and network (or a uv cache).
#   bash tools/make_old_ort_envs.sh [DIR]      # default ~/.cache/bearhuss_ort
# Windows: uv venv -p 3.10 ort114 ; uv pip install -p ort114\Scripts\python.exe onnxruntime==1.14.1 "numpy<2"
set -euo pipefail
DIR=${1:-$HOME/.cache/bearhuss_ort}
UV=${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}
mkdir -p "$DIR"
# version:python  (onnxruntime 1.14 has no wheels for python > 3.10)
for pair in 1.14.1:3.10 1.16.3:3.11; do
  v=${pair%%:*}; py=${pair##*:}; d="$DIR/ort${v//./}"
  [ -x "$d/bin/python" ] || "$UV" venv -q -p "$py" "$d"
  "$UV" pip install -q -p "$d/bin/python" "onnxruntime==$v" "numpy<2"
  echo "$d/bin/python  -> onnxruntime $("$d/bin/python" -c 'import onnxruntime as o; print(o.__version__)')"
done
