# Cloud GPU package (15 Dec AWS hosts)

Goal: on event day, a fresh AWS GPU host becomes a second training machine with **one command** from the laptop.

```bash
# on the laptop, once (rebuild after new checkpoints/commits):
cloud/make_bundle.sh                        # -> ~/bearhuss_dist/bearhuss_bundle_latest.tar (~600 MB)

# on event day:
SSH_OPTS="-i ~/.ssh/aws.pem" cloud/deploy.sh ubuntu@<host>     # copy + install + smoke test
ssh -i ~/.ssh/aws.pem ubuntu@<host>
source ~/bearhuss/env.sh
bh train ~/clips/new.csv 500 /opt/bearhuss/ckpt/logs/dance20s_w1/model_2999.pt   # Docker mode
bh train ~/clips/new.csv 500 ~/bearhuss/ckpt/logs/dance20s_w1/model_2999.pt      # native mode

# back on the laptop, pull results (repeatable; WATCH=300 to keep pulling):
SSH_OPTS="-i ~/.ssh/aws.pem" cloud/sync_from_remote.sh ubuntu@<host>   # -> remote_runs/<host>/
```

**Fresh-machine test (for a teammate, times boot → training):**

```bash
# 0) note the time; machine has an NVIDIA driver (nvidia-smi works)
tar xf bearhuss_bundle_*.tar
bash bearhuss_bundle/install.sh              # Docker if usable, else native; ends with SMOKE ALL PASS
source ~/bearhuss/env.sh
time bh train ~/bearhuss/ckpt/motions/walk1_subject1.csv 50     # native
time bh train /opt/bearhuss/ckpt/motions/walk1_subject1.csv 50  # Docker (path inside the image)
ls ~/bearhuss/runs/                          # checkpoints, eval CSV, demo.mp4, timing_log.csv
```
With a prebuilt registry image, replace the install line with `BH_IMAGE=<image> bash bearhuss_bundle/install.sh --docker`.

Playground version: branch **`ness-g23` at `66f8981`** = `ness-w1` (`a475ac3`, the reward branch we train with) + the `G1_VARIANT` switch for `ROBOT=g1_23` / `ROBOT=r1`; `ROBOT=g1_29` (default) behaves as on `ness-w1`. `e8fd2fb` in the top README is the older upstream baseline. Override with `MJP_BRANCH=ness-w1 cloud/make_bundle.sh`.

`bh help` lists the verbs: `train` (= `pipeline/new_clip.sh`, same env vars: `NO_SE EXPORT NWORLD SEED START_S END_S SPEED FORCE ROBOT`), `smoke`, `gpu`, `validate` (ONNX), `check-interface`, `export`, `ckpt`, `py`, `shell`. They are the same in Docker and native mode.

If the organizers' host has no ssh from outside (web console only), copy the tar any way you can and run `tar xf bearhuss_bundle.tar && bash bearhuss_bundle/install.sh`.

## Starter-kit extra dependencies

`bh pip install <pkg>` or `bh pip install -r starter_kit_requirements.txt`. By default it is constrained to our current pins, so it fails loudly instead of silently changing torch/mujoco/numpy; `BH_PIN=0 bh pip install ...` allows changes. In Docker mode it rebuilds the local image on top of itself, so the package stays installed.

## No Docker (SageMaker / Jupyter / no root)

`install.sh` falls back to `bootstrap.sh` automatically (or `--native`). It needs no root: Python 3.12 comes from uv (into `~/bearhuss/python`), system packages are skipped if `sudo` is unavailable (training is fine; only the video needs libEGL or OSMesa). **Use `install.sh --native` first.** A plain-`pip` fallback is below, but it is NOT verified: on 10 Dec it failed twice here on read timeouts from pypi.nvidia.com (pip follows the pytorch index there for some nvidia-* wheels; uv took them from PyPI and worked). The exact frozen lists are `requirements/lock-cu12.txt` and `lock-cu13.txt` (Python 3.12):

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install --no-deps --find-links bearhuss_bundle/wheelhouse \
    --extra-index-url https://download.pytorch.org/whl/cu129 -r bearhuss_bundle/repo/cloud/requirements/lock-cu12.txt
pip install --no-deps -e bearhuss_bundle/playground -e bearhuss_bundle/playground/third_party/reaf_sim
```

## What `install.sh` does

1. Prints GPU, driver, compute capability, disk.
2. **Docker mode** if `docker run --gpus all` works (Docker + NVIDIA Container Toolkit, e.g. AWS Deep Learning AMIs): builds `bearhuss:<flavor>` from the bundle (5-10 min, downloads torch), installs a host `bh` wrapper that runs each verb in a container with `~/bearhuss/runs` and `$HOME` mounted.
   **Native mode** otherwise (`--native` to force): `bootstrap.sh` makes a uv-managed Python 3.12 venv in `~/bearhuss` with the exact pins. The Dockerfile runs the same `bootstrap.sh`, so both modes install the same packages.
3. Runs `bh smoke`: GPU visible to torch and warp → 20-iteration warm start from the bundled `walk_w1` checkpoint (proves checkpoint compatibility) → quick eval → video → ONNX export → `tools/validate_onnx.py`. Ends with `SMOKE ALL PASS`.

## Which CUDA build, and why

Our stack is **PyTorch + MuJoCo Warp (NVIDIA Warp) + RSL-RL**; it does not use JAX. torch and warp wheels ship their own CUDA runtime, so the image is plain `ubuntu:24.04` and only the **host driver** matters. Two flavours, picked automatically from the driver:

| flavour | torch | warp | needs | covers |
|---|---|---|---|---|
| `cu13` | 2.15.0 (CUDA 13.2) | 1.19.0 (CUDA 13) | driver ≥ 580, sm ≥ 7.5 | T4, A10G, L4, L40S, A100, H100, Blackwell. **Identical to the laptop** (`env_lock/playground_requirements.txt`) |
| `cu12` | 2.13.0+cu129 | 1.19.0+cu12 | driver ≥ 525 | the same GPUs on older drivers (AWS AMIs often ship 535/550/570) |

Rule: driver ≥ 580 and sm ≥ 7.5 → `cu13`, else driver ≥ 525 → `cu12`, else stop. Override with `--flavor`.

- Why not one build for all: CUDA 13 wheels refuse drivers older than 580, and we cannot know the AMI's driver before 15 Dec. CUDA 12.9 wheels run on any driver ≥ 525 and still contain Blackwell (sm_120) kernels.
- Why torch 2.13 for cu12: 2.15 (laptop) exists only as a CUDA 13 build. 2.13 is the newest cu129 build, and it is exactly what Playground's own `pyproject.toml` pins for its `cu12` group (`torch<2.14`, cu129 index).
- Everything else (mujoco 4.0.2.dev1032121181, mujoco_warp f712636, rsl-rl 5.4.2, numpy, onnx...) is pinned to the laptop's versions in both flavours (`requirements/base.txt`, installed `--no-deps`).
- Why not an `nvidia/cuda` base image: the CUDA in the image would have to be no newer than the host driver, which we cannot know in advance. With a plain base the only requirement is the driver minimum in the table, and `--gpus all` (NVIDIA Container Toolkit) injects the host's driver libraries, including EGL for headless rendering (`MUJOCO_GL=egl`; `osmesa` also installed as a fallback).
- Menagerie robot assets: Playground git-clones them on first use. The bundle ships the laptop's cache (`playground/.local`: menagerie + unitree_mujoco for R1), so the host needs no GitHub access for this.
- V100 (sm_70, p3 instances) is **not supported**: neither torch build has sm_70 kernels (checked: both list sm_75 … sm_120). K80/P100 neither. Ask for g4dn (T4), g5 (A10G), g6 (L4), p4 (A100) or newer.

## What the bundle contains (`make_bundle.sh`)

`repo/` (this branch, with .git) · `playground/` (Playground on `ness-w1`, with .git) · `wheelhouse/` (mujoco dev wheels, because the nightly index rotates old builds out; mujoco_warp and gdm_robotics wheels built from the pinned commits, so no GitHub access is needed; warp `+cu12`, which is only on GitHub releases) · `ckpt/` (newest checkpoint of every run with ≥ 100 iterations, reference motions, `SHA256SUMS` checked at install) · `bin/uv` · `install.sh`.
Torch/CUDA wheels are not bundled (several GB): the host downloads them from PyPI / download.pytorch.org.

## Prebuilt image in a registry (optional, needs your credentials)

Building on the host takes 5-10 min. To skip that, push the image once from the laptop (needs a Docker Hub or GHCR login, which this machine does not have):

```bash
docker login ghcr.io -u Nessilar01            # token with write:packages
docker tag bearhuss:cu12 ghcr.io/nessilar01/bearhuss:cu12
docker push ghcr.io/nessilar01/bearhuss:cu12  # ~6 GB upload; make the package private on GitHub
# on the host (after docker login ghcr.io):
BH_IMAGE=ghcr.io/nessilar01/bearhuss:cu12 bash bearhuss_bundle/install.sh --docker
```

## Files

| file | runs on | what |
|---|---|---|
| `make_bundle.sh` | laptop | build the tarball |
| `deploy.sh` | laptop | rsync tarball to host + run `install.sh` there |
| `install.sh` | host | Docker or native install + smoke test |
| `bootstrap.sh` | host / docker build | native installer (venv, pins, flavour) |
| `Dockerfile` | host | image = ubuntu:24.04 + `bootstrap.sh` |
| `bh`, `smoke_test.sh` | host | day-of commands, smoke test |
| `sync_from_remote.sh` | laptop | pull runs back (`LIGHT=1` = newest checkpoint per run only) |
| `requirements/` | | pins split out of `env_lock/playground_requirements.txt` |
