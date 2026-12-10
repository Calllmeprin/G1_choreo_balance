#!/usr/bin/env bash
# install.sh — THE one command on a fresh GPU host (copied to the bundle root by make_bundle.sh).
#   bash bearhuss_bundle/install.sh [--docker | --native] [--flavor auto|cu12|cu13] [--prefix DIR] [--no-smoke]
# Default: Docker if `docker run --gpus all` works on this host, else a native venv (bootstrap.sh).
# Afterwards:  source ~/bearhuss/env.sh && bh help      (same verbs in both modes)
# Runs land in ~/bearhuss/runs (pull them home with cloud/sync_from_remote.sh on the laptop).
set -euo pipefail
B="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE=auto; FLAVOR=auto; PREFIX="$HOME/bearhuss"; SMOKE=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --docker) MODE=docker; shift;; --native) MODE=native; shift;;
    --flavor) FLAVOR="$2"; shift 2;; --prefix) PREFIX="$2"; shift 2;;
    --no-smoke) SMOKE=0; shift;; *) echo "unknown arg $1"; exit 2;;
  esac
done
cat "$B/BUNDLE_INFO" 2>/dev/null || true
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv 2>/dev/null || echo "!! nvidia-smi not working"
df -h "$HOME" | tail -1

DOCKER=docker; docker info >/dev/null 2>&1 || DOCKER="sudo -n docker"
docker_gpu_ok() { $DOCKER run --rm --gpus all ubuntu:24.04 nvidia-smi -L >/dev/null 2>&1; }
if [[ "$MODE" == auto ]]; then
  if command -v docker >/dev/null && $DOCKER info >/dev/null 2>&1 && docker_gpu_ok; then MODE=docker; else MODE=native; fi
fi
echo "== install mode: $MODE"

if [[ "$MODE" == native ]]; then
  args=(--prefix "$PREFIX" --flavor "$FLAVOR"); (( SMOKE )) || args+=(--no-smoke)
  exec bash "$B/repo/cloud/bootstrap.sh" "${args[@]}"
fi

# ---- Docker ---------------------------------------------------------------
docker_gpu_ok || { echo "!! docker cannot see the GPU (NVIDIA Container Toolkit missing?). Re-run with --native."; exit 1; }
if [[ "$FLAVOR" == auto ]]; then
  drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"; major="${drv%%.*}"
  cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)"; cc10="$(awk -v c="$cc" 'BEGIN{printf "%d", c*10}')"
  (( cc10 >= 75 )) || { echo "!! compute capability $cc < 7.5 (V100/P100): unsupported GPU"; exit 1; }
  if (( major >= 580 && cc10 >= 75 )); then FLAVOR=cu13; elif (( major >= 525 )); then FLAVOR=cu12
  else echo "!! driver $drv < 525 unsupported"; exit 1; fi
fi
IMG="bearhuss:$FLAVOR"
if [[ -n "${BH_IMAGE:-}" ]]; then        # prebuilt image from a registry (see cloud/README.md)
  $DOCKER pull "$BH_IMAGE" && $DOCKER tag "$BH_IMAGE" "$IMG"
elif ! $DOCKER image inspect "$IMG" >/dev/null 2>&1; then
  echo "== docker build $IMG (5-10 min, downloads torch)"
  bk=0; $DOCKER buildx version >/dev/null 2>&1 && bk=1   # legacy builder if buildx is missing
  DOCKER_BUILDKIT=$bk $DOCKER build -f "$B/repo/cloud/Dockerfile" --build-arg FLAVOR="$FLAVOR" -t "$IMG" "$B"
fi
mkdir -p "$PREFIX"/{bin,runs,home,clips}
cp -a "$B/ckpt" "$PREFIX/" 2>/dev/null || true      # host copy, handy for scp/inspection
cat > "$PREFIX/bin/bh" <<EOF
#!/usr/bin/env bash
# Host wrapper: runs \`bh <verb>\` inside $IMG. Host paths under \$HOME work as-is (mounted at the same path).
tty=(); [[ -t 0 && -t 1 ]] && tty=(-it)
if [[ "\${1:-}" == pip ]]; then   # extra deps -> rebuild the image on top of itself (persistent, runs as root)
  shift; [[ "\${1:-}" == install ]] && shift
  d="\$(mktemp -d)"; args=""; for a in "\$@"; do args+=" '\$a'"; done
  if [[ "\${1:-}" == -r ]]; then cp "\$2" "\$d/req.txt"; args="-r /tmp/req.txt"; fi
  printf 'FROM %s\nCOPY . /tmp/\nRUN BH_PIN=\${BH_PIN:-1} bh pip install %s\n' "$IMG" "\$args" > "\$d/Dockerfile"
  exec $DOCKER build -q -t "$IMG" "\$d"
fi
exec $DOCKER run --rm "\${tty[@]}" --gpus all --ipc=host --user "\$(id -u):\$(id -g)" \\
  -e HOME=/opt/bh-home -v "$PREFIX/home:/opt/bh-home" \\
  -v "$PREFIX/runs:/opt/bearhuss/repo/runs" -v "\$HOME:\$HOME" -w "\$PWD" \\
  -e NO_SE -e EXPORT -e NWORLD -e SEED -e SAVE_EVERY -e START_S -e END_S -e SPEED -e FORCE -e ROBOT \\
  -e SMOKE_ITERS -e SMOKE_NWORLD -e SMOKE_CKPT -e BH_PIN \\
  $IMG "\$@"
EOF
chmod +x "$PREFIX/bin/bh"
printf 'export BH_PREFIX=%s\nexport PATH=%s/bin:$PATH\n' "$PREFIX" "$PREFIX" > "$PREFIX/env.sh"
echo "$FLAVOR docker" > "$PREFIX/FLAVOR"
echo "== installed ($IMG). Use: source $PREFIX/env.sh && bh help"
(( SMOKE )) && "$PREFIX/bin/bh" smoke
exit 0
