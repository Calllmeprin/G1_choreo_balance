# sim2sim: run policy.onnx in plain MuJoCo

- `export_mjcf.py --robot <g1_23|r1|r1_26|g1_29> --out_dir D`: saves the exact training model (Playground scene) as `D/<robot>_scene.xml` + `D/assets/` and checks it equals the training model.
- `run_onnx_in_mujoco.py --xml ... --profile robots/profiles/<robot>.yaml --onnx ... --motion ref.npz [--viewer]`: rebuilds the training observation (play mode, no noise, no pushes) and reports survival and torso tracking error. Needs `pip install mujoco onnxruntime numpy pyyaml`.

Results on 2026-12-10 (CPU MuJoCo 4.1.0; dance1 0-20 s; policies trained 3000 iterations at push ×1.5):

| Robot | Policy | Result |
|---|---|---|
| g1_23 | `ready/runs/dance1_first20s_1210_1739/export/policy.onnx` | OK 19.98 s / 19.98 s, mean torso error 0.038 m (max 0.116) |
| r1 | `monitor/runs/dance1_first20s_1210_1932/export/policy.onnx` | OK 19.98 s, 0.047 m (max 0.123) |
| r1_26 | the r1 policy adapted by `tools/adapt_onnx_joints.py` | OK 19.98 s, 0.044 m (max 0.119) |
| g1_23, actions forced to 0 (control) | | FELL at 0.74 s |
