#!/usr/bin/env bash
# make_bundle.sh — run on the TRAINING LAPTOP. Builds one tarball with everything a fresh
# GPU host needs that is not reliably on the public internet:
#   repo/        this repo (git clone of the current branch, with .git)
#   playground/  MuJoCo Playground checkout (branch ness-w1, with .git)
#   wheelhouse/  mujoco 4.0.2 dev wheels (nightly index rotates), mujoco_warp + gdm_robotics
#                wheels built from the pinned git commits, warp-lang 1.19.0+cu12 (GitHub asset)
#   ckpt/        newest checkpoint of every real run + reference motions, with SHA256SUMS
#   bin/uv       the uv binary (no curl | sh on the remote)
#   install.sh   entry point on the remote (Docker if usable, else native venv)
# Torch/CUDA wheels are NOT bundled (several GB); the remote downloads them from PyPI /
# download.pytorch.org, which AWS reaches fast.
#
# Usage: cloud/make_bundle.sh [out_dir=~/bearhuss_dist]
#   MJP_DIR=~/mujoco_playground  CKPT_ROOTS="<dirs to scan for model_*.pt>"
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
OUT="${1:-$HOME/bearhuss_dist}"
MJP_DIR="${MJP_DIR:-$HOME/mujoco_playground}"
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
CKPT_ROOTS="${CKPT_ROOTS:-$HOME/src/G1_choreo_balance/runs $HOME/g1_choreo_balance/logs}"
MOTIONS="${MOTIONS:-$HOME/g1_choreo_balance/motions}"
MIN_ITER="${MIN_ITER:-100}"          # skip smoke runs (model_0 / model_29 ...)
STAMP="$(date +%Y%m%d_%H%M)"
STAGE="$OUT/bearhuss_bundle"
rm -rf "$STAGE"; mkdir -p "$STAGE"/{wheelhouse,ckpt,bin}

echo "== repo: $(git -C "$REPO" rev-parse --abbrev-ref HEAD) $(git -C "$REPO" rev-parse --short HEAD)"
[[ -z "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]] || echo "!! repo has uncommitted changes; the bundle uses the last COMMIT"
git clone -q --no-hardlinks --branch "$(git -C "$REPO" rev-parse --abbrev-ref HEAD)" "$REPO" "$STAGE/repo"
git -C "$STAGE/repo" remote remove origin

# Playground branch: ness-g23 = ness-w1 + G1_VARIANT switch (g1_29 unchanged, adds g1_23 and r1).
MJP_BRANCH="${MJP_BRANCH:-ness-g23}"
echo "== playground: $MJP_BRANCH $(git -C "$MJP_DIR" rev-parse --short "$MJP_BRANCH")"
git clone -q --no-hardlinks --branch "$MJP_BRANCH" "$MJP_DIR" "$STAGE/playground"
git -C "$STAGE/playground" remote remove origin
# Playground git-clones mujoco_menagerie (and, for ROBOT=r1, unitree_mujoco) assets into <repo>/.local on first use (needs GitHub +
# a writable dir). Ship the laptop's cache so the host never clones (and works offline).
[[ -d "$MJP_DIR/.local" ]] && cp -a "$MJP_DIR/.local" "$STAGE/playground/.local" \
  || echo "!! no $MJP_DIR/.local asset cache: hosts will clone menagerie from GitHub on first run"

# ---- wheelhouse ----------------------------------------------------------
WH="$STAGE/wheelhouse"
PIPDL=("$UV" tool run --quiet pip download --quiet --no-deps --only-binary=:all:
       --python-version 3.12 --implementation cp --abi cp312 --platform manylinux_2_28_x86_64 -d "$WH")
"${PIPDL[@]}" --index-url https://py.mujoco.org/ --extra-index-url https://pypi.org/simple \
  -r "$REPO/cloud/requirements/mujoco_wheelhouse.txt"
curl -fsSL -o "$WH/warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl" \
  "https://github.com/NVIDIA/warp/releases/download/v1.19.0/warp_lang-1.19.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl"
# git deps -> wheels (pure python), built once here so the remote never needs GitHub
"$UV" tool run --quiet pip wheel --quiet --no-deps -w "$WH" -r "$REPO/cloud/requirements/git_deps.txt"
ls -la "$WH"

# ---- checkpoints + motions -------------------------------------------------
for root in $CKPT_ROOTS; do
  [[ -d "$root" ]] || continue
  find "$root" -name 'model_*.pt' -printf '%h\n' | sort -u | while read -r d; do
    f="$(ls "$d"/model_*.pt | sed -E 's/.*model_([0-9]+)\.pt$/\1 &/' | sort -n | tail -1)"
    it="${f%% *}"; f="${f#* }"
    (( it >= MIN_ITER )) || continue
    rel="$(basename "$root")/${d#$root/}"; rel="${rel%/train}"
    mkdir -p "$STAGE/ckpt/$rel"; cp "$f" "$STAGE/ckpt/$rel/"
    # keep the reference motion and config next to the checkpoint when present
    for extra in "$d/../ref.npz" "$d/../lint.json" "$d"/*.yaml "$d"/params/*.yaml; do
      [[ -f "$extra" ]] && cp "$extra" "$STAGE/ckpt/$rel/" || true
    done
  done
done
[[ -d "$MOTIONS" ]] && { mkdir -p "$STAGE/ckpt/motions"; cp "$MOTIONS"/*.csv "$MOTIONS"/*.npz "$STAGE/ckpt/motions/"; }
( cd "$STAGE/ckpt" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
echo "== checkpoints: $(grep -c 'model_' "$STAGE/ckpt/SHA256SUMS") models, $(du -sh "$STAGE/ckpt" | cut -f1)"

# ---- tools -----------------------------------------------------------------
cp "$UV" "$STAGE/bin/uv"
cp "$REPO/cloud/install.sh" "$STAGE/install.sh"
cp "$REPO/cloud/Dockerfile.dockerignore" "$STAGE/.dockerignore"   # legacy docker builder reads only this
cat > "$STAGE/BUNDLE_INFO" <<INFO
built=$STAMP host=$(hostname)
repo=$(git -C "$REPO" rev-parse --abbrev-ref HEAD)@$(git -C "$REPO" rev-parse HEAD)
playground=$MJP_BRANCH@$(git -C "$MJP_DIR" rev-parse "$MJP_BRANCH")
INFO

TAR="$OUT/bearhuss_bundle_$STAMP.tar"
tar -C "$OUT" -cf "$TAR" bearhuss_bundle
ln -sfn "$(basename "$TAR")" "$OUT/bearhuss_bundle_latest.tar"
sha256sum "$TAR" > "$TAR.sha256"
echo "== bundle: $TAR ($(du -h "$TAR" | cut -f1))"
