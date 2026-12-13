#!/usr/bin/env bash
# smoke_test.sh — proves a fresh host can do the whole day-of loop, in ~3-5 min:
#   1. GPU visible to torch AND warp, and torch has kernels for this GPU's arch
#   2. warm start from a bundled checkpoint (also proves checkpoint compatibility),
#      SMOKE_ITERS iterations on a 10 s slice of the walk clip, quick eval, video, ONNX export
#   3. tools/validate_onnx.py on the exported policy.onnx (single-file, shape, latency)
# Env: SMOKE_ITERS (20)  SMOKE_NWORLD (1024)  SMOKE_CKPT (bundled walk_w1)
set -euo pipefail
: "${BH_PREFIX:?source env.sh first}"
REPO="$BH_PREFIX/repo"; CK="$BH_PREFIX/ckpt"
ITERS="${SMOKE_ITERS:-20}"; NW="${SMOKE_NWORLD:-1024}"
INIT="${SMOKE_CKPT:-$CK/logs/walk_w1/model_2999.pt}"
CLIP="$CK/motions/walk1_subject1.csv"
pass() { echo "SMOKE PASS: $*"; }

echo "== [1/3] GPU"
"$PY" - <<'EOF'
import sys, torch, warp as wp
assert torch.cuda.is_available(), "torch sees no GPU"
cc = "sm_%d%d" % torch.cuda.get_device_capability()
archs = torch.cuda.get_arch_list()
print("torch", torch.__version__, "| GPU", torch.cuda.get_device_name(), cc, "| archs", archs)
# PTX of a lower arch also runs (JIT), but warn: first call is slow and not what we tested.
if cc not in archs:
    print("WARN: no native kernels for", cc, "- relying on PTX JIT")
x = torch.randn(1024, 1024, device="cuda"); (x @ x).sum().item()
wp.init(); assert wp.get_cuda_device_count() > 0, "warp sees no GPU"
print("warp", wp.__version__, "OK on", wp.get_cuda_device(0))
EOF
pass "gpu"

echo "== [2/3] train ${ITERS} it (warm start from $(basename "$(dirname "$INIT")")/$(basename "$INIT")), eval, render, export"
before="$(ls -d "$REPO"/runs/walk1_subject1_* 2>/dev/null | sort | tail -1 || true)"
END_S=10 NWORLD="$NW" SAVE_EVERY=10 EXPORT=1 FORCE=1 \
  "$REPO/pipeline/new_clip.sh" "$CLIP" "$ITERS" "$INIT"
RUN="$(ls -d "$REPO"/runs/walk1_subject1_* | sort | tail -1)"
[[ "$RUN" != "$before" ]] || { echo "!! no new run folder"; exit 1; }
ls "$RUN"/train/model_*.pt >/dev/null && pass "train ($RUN)"
[[ -s "$RUN/eval/results.csv" ]] && pass "eval" || { echo "!! eval missing"; exit 1; }
[[ -s "$RUN/demo.mp4" ]] && pass "render" || echo "SMOKE WARN: no demo.mp4 (rendering; training is unaffected)"

echo "== [3/3] ONNX"
ONNX="$RUN/export/policy.onnx"
[[ -s "$ONNX" ]] || { echo "!! export missing"; exit 1; }
[[ ! -e "$ONNX.data" ]] || { echo "!! external weights file next to policy.onnx"; exit 1; }
"$REPO/.venv-tools/bin/python" "$REPO/tools/validate_onnx.py" --onnx "$ONNX" --json "$RUN/export/validate.json"
pass "onnx validate"
echo "SMOKE ALL PASS  flavor=$(cat "$BH_PREFIX/FLAVOR" 2>/dev/null)  run=$RUN"
