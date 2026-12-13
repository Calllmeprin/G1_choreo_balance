#!/usr/bin/env bash
# bootstrap.sh — native install (no Docker needed) of the BEARHUSS training stack on a
# fresh Linux GPU host. The Dockerfile runs this same script, so both paths install
# exactly the same thing.
#
# Usage (from an unpacked bundle, see make_bundle.sh):
#   bash bearhuss_bundle/repo/cloud/bootstrap.sh [--prefix DIR] [--flavor auto|cu12|cu13]
#                                                 [--no-apt] [--no-smoke]
#
#   --prefix   install dir (default ~/bearhuss). Gets repo/ playground/ ckpt/ bin/bh env.sh
#   --flavor   auto (default): driver >= 580 and compute capability >= 7.5 -> cu13
#              (bit-for-bit the laptop's torch 2.15/CUDA 13 stack), else driver >= 525 -> cu12
#              (torch 2.13+cu129, warp 1.19.0+cu12). See cloud/README.md for why.
#   --no-apt   skip system packages (no root/sudo)
#   --no-smoke skip the GPU smoke test at the end (the Docker build uses this: no GPU there)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE="$(cd "$HERE/../.." && pwd)"          # .../bearhuss_bundle
PREFIX="$HOME/bearhuss"; FLAVOR=auto; DO_APT=1; DO_SMOKE=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2;;
    --flavor) FLAVOR="$2"; shift 2;;
    --no-apt) DO_APT=0; shift;;
    --no-smoke) DO_SMOKE=0; shift;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done
log() { echo -e "\n== $*"; }
die() { echo "!! $*" >&2; exit 1; }
[[ -d "$BUNDLE/repo" && -d "$BUNDLE/playground" && -x "$BUNDLE/bin/uv" ]] \
  || die "run me from an unpacked bundle (expected $BUNDLE/{repo,playground,bin/uv})"
UV="$BUNDLE/bin/uv"
REQ="$BUNDLE/repo/cloud/requirements"
WH="$BUNDLE/wheelhouse"

# ---------------------------------------------------------------------------
# 1) GPU / driver -> flavor
# ---------------------------------------------------------------------------
DRV=""; CC=""; GPU=""
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  DRV="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')"
  CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')" || true
  GPU="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
  log "GPU: $GPU | driver $DRV | compute capability ${CC:-?} | $(nvidia-smi -L | wc -l) GPU(s)"
else
  log "no working nvidia-smi (fine inside 'docker build'; NOT fine for training)"
fi
if [[ -n "$CC" ]] && (( $(awk -v c="$CC" 'BEGIN{printf "%d", c*10}') < 75 )); then
  die "GPU compute capability $CC < 7.5 (V100/P100/K80): no torch build here has kernels for it. Use T4/A10G/L4/A100 or newer."
fi
if [[ "$FLAVOR" == auto ]]; then
  [[ -n "$DRV" ]] || die "--flavor auto needs a GPU; pass --flavor cu12 or cu13"
  major="${DRV%%.*}"
  cc10="$(awk -v c="${CC:-0}" 'BEGIN{printf "%d", c*10}')"
  if (( major >= 580 )) && { [[ -z "$CC" ]] || (( cc10 >= 75 )); }; then FLAVOR=cu13
  elif (( major >= 525 )); then FLAVOR=cu12
  else die "driver $DRV is older than 525: no supported torch/warp build. Use a newer AMI or the Docker path with a newer host driver."
  fi
fi
[[ "$FLAVOR" == cu12 || "$FLAVOR" == cu13 ]] || die "bad flavor $FLAVOR"
log "flavor: $FLAVOR  prefix: $PREFIX"

# ---------------------------------------------------------------------------
# 2) System packages (best effort): git, EGL/OSMesa for rendering, rsync
# ---------------------------------------------------------------------------
if (( DO_APT )); then
  SUDO=""; [[ $EUID -ne 0 ]] && SUDO="sudo -n"
  if command -v apt-get >/dev/null; then
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get update -qq && \
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      git ca-certificates curl rsync libegl1 libgl1 libglvnd0 libosmesa6 libglib2.0-0 \
      >/dev/null || echo "!! apt-get failed (no sudo?); continuing, rendering may not work"
  elif command -v dnf >/dev/null; then
    $SUDO dnf install -y -q git rsync mesa-libEGL mesa-libGL mesa-libOSMesa glib2 \
      || echo "!! dnf failed; continuing"
  else
    echo "!! no apt-get/dnf; install git + libEGL/libOSMesa yourself if rendering fails"
  fi
fi

# ---------------------------------------------------------------------------
# 3) Lay out PREFIX: repo, playground (git checkouts), checkpoints
# ---------------------------------------------------------------------------
mkdir -p "$PREFIX/bin"
for d in repo playground; do
  if [[ -e "$PREFIX/$d" ]]; then
    log "$PREFIX/$d exists, keeping it (delete it to reinstall)"
  else
    cp -a "$BUNDLE/$d" "$PREFIX/$d"
  fi
done
if [[ -d "$BUNDLE/ckpt" ]]; then
  mkdir -p "$PREFIX/ckpt"; cp -a "$BUNDLE/ckpt/." "$PREFIX/ckpt/"
  ( cd "$PREFIX/ckpt" && sha256sum --quiet -c SHA256SUMS ) && log "checkpoints: sha256 OK ($(grep -c model_ "$PREFIX/ckpt/SHA256SUMS") models)" \
    || die "checkpoint sha256 mismatch"
fi
mkdir -p "$PREFIX/repo/runs"
[[ -e "$PREFIX/runs" ]] || ln -s repo/runs "$PREFIX/runs"   # same path as the Docker install

# ---------------------------------------------------------------------------
# 4) Python 3.12 venv with the exact pins (uv-managed Python: same on 22.04/24.04/AL2023)
# ---------------------------------------------------------------------------
export UV_PYTHON_INSTALL_DIR="$PREFIX/python"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PREFIX/.uv-cache}"
export UV_LINK_MODE=copy
VENV="$PREFIX/playground/.venv"
PY="$VENV/bin/python"
if [[ ! -x "$PY" ]]; then
  log "creating venv (Python 3.12)"
  "$UV" venv -q --managed-python --python 3.12 "$VENV"
fi
pipi() { "$UV" pip install -q --python "$PY" "$@"; }

log "base packages (exact pins, --no-deps)"
pipi --no-deps -r "$REQ/base.txt"
log "mujoco dev wheels + mujoco_warp + gdm_robotics (from bundled wheelhouse)"
pipi --no-deps --no-index --find-links "$WH" -r "$REQ/mujoco_wheelhouse.txt"
pipi --no-deps "$WH"/mujoco_warp-*.whl "$WH"/gdm_robotics-*.whl

log "CUDA stack: $FLAVOR"
if [[ "$FLAVOR" == cu13 ]]; then
  pipi --no-deps -r "$REQ/cu13.txt"
else
  pipi -r "$REQ/cu12.txt" --index-url https://download.pytorch.org/whl/cu129 \
       --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
  pipi --no-deps --reinstall "$WH"/warp_lang-1.19.0+cu12-*.whl
fi
log "editable Playground + reaf_sim"
pipi --no-deps -e "$PREFIX/playground" -e "$PREFIX/playground/third_party/reaf_sim"
echo "$FLAVOR" > "$PREFIX/FLAVOR"

log "tools venv (ONNX validator / interface checker)"
[[ -x "$PREFIX/repo/.venv-tools/bin/python" ]] || "$UV" venv -q --managed-python --python 3.12 "$PREFIX/repo/.venv-tools"
"$UV" pip install -q --python "$PREFIX/repo/.venv-tools/bin/python" -r "$PREFIX/repo/tools/requirements-tools.txt"

# import check (no GPU needed)
"$PY" - <<'PYEOF'
import torch, warp, mujoco, mujoco_warp, rsl_rl, mujoco_playground  # noqa
print(f"imports OK: torch {torch.__version__} (CUDA {torch.version.cuda}, archs {torch.cuda.get_arch_list()}), "
      f"warp {warp.__version__}, mujoco {mujoco.__version__}")
PYEOF

# ---------------------------------------------------------------------------
# 5) env.sh + `bh` command
# ---------------------------------------------------------------------------
cat > "$PREFIX/env.sh" <<ENV
export BH_PREFIX="$PREFIX"
export MJP_DIR="$PREFIX/playground"
export PY="$PY"
export MUJOCO_GL="\${MUJOCO_GL:-egl}"
export PATH="$PREFIX/bin:\$PATH"
ENV
cp "$PREFIX/repo/cloud/bh" "$PREFIX/bin/bh"; chmod +x "$PREFIX/bin/bh"
cp "$UV" "$PREFIX/bin/uv"   # for `bh pip install <starter-kit deps>`
log "installed. Use:  source $PREFIX/env.sh && bh help"

if (( DO_SMOKE )); then
  # shellcheck disable=SC1091
  source "$PREFIX/env.sh"
  bh smoke
fi
