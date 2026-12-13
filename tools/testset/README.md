# Test-motion set (4 categories)

Spec: `testset.yaml` (sequences = chained clips, transitions = fast clip
switching, continuous = long clips, balance = scripted pushes).

```bash
# build CSVs (+ seams, lint, push times); --npz also writes ref.npz per case
python tools/testset/build_testset.py --out ~/clips/testset/g1_29
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu PYTHONPATH=~/mujoco_playground-g23 \
  MUJOCO_PLAYGROUND_LOCAL_DIR=~/mujoco_playground/.local \
  ~/mujoco_playground/.venv/bin/python tools/testset/build_testset.py \
  --robot g1_23 --out ~/clips/testset/g1_23 --npz

# run through the CPU safety gate (one onnx for all, or --policy_map per case)
.venv-tools/bin/python tools/testset/run_testset.py \
  --manifest ~/clips/testset/g1_23/manifest.json --robot g1_23 \
  --train_xml runs/mjcf/g1_23_mjcf/g1_23_scene.xml --onnx policy.onnx --out runs/testset
# GPU benchmark commands (printed, not run)
... --benchmark_ckpt model_2999.pt --dry_run
```

Scripted pushes are a new opt-in safety scenario key `push_schedule`
(`tools/safety/sim.py`), so `safety_check.py --config` can use them directly.

First results (2026-12-11, CPU): G1-23 and R1 dance1 policies PASS
`push_dance1_scripted` (4 pushes up to 1.5x) and `push_dance1_fastest` (2x at
the most violent frame); torso error max 0.12 -> 0.20 m (G1-23), 0.25 m (R1).
The dance1-only G1-23 policy FAILS `switch_fast_smart` (falls 6.9-9.8 s, in the
first foreign piece) - expected; this is the bar for a multi-clip policy.
Other cases have no matching policy yet (SKIP).
