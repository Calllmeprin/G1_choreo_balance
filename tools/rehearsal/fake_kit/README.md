# ⚠ FAKE STARTER KIT — rehearsal only (written by our team, 11 Dec) ⚠

Nothing in this folder comes from the organizers. It imitates what they said
they will hand over on 15 Dec (MuJoCo shared eval env, starter kit + I/O spec,
fixed input features, ONE .onnx file, Unitree G1 23-DoF or R1). Every number
and convention is a **guess**, chosen so the rehearsal hits the places where
our pipeline can break.

## Contents

| Path | What |
|---|---|
| `robots/g1_23dof/` | Unitree's official `g1_23dof.xml` + `scene_23dof.xml` + meshes (unitree_mujoco, BSD-3), unmodified: **motor (torque) actuators**, 6 dummy joints at z=20, IMU site `imu` at the pelvis origin |
| `robots/r1/` | Unitree's official R1 MJCF (same source) |
| `spec/io_spec_v1_g1_23_beyondmimic.json` | V1: G1-23, BeyondMimic-style tracking inputs, other order/scales/default pose than ours, uniform action scale 0.25 |
| `spec/io_spec_v2_r1_history_xyzw_abs.json` | V2: R1, no state estimation, history 3 frame-major newest-first, `base_quat` xyzw, absolute targets, dynamic batch, opset <= 17 |
| `spec/io_spec_v3_g1_23_phase_only.json` | V3: G1-23, proprioception + motion phase only (no reference joints as input) |
| `motion_format.md` | the `motion.npz` a team submits next to `policy.onnx` |
| `eval/evaluate.py` | runs a submission in the robot MJCF with the spec's observation, torque PD at `sim_dt`, scores tracking |
| `eval/check_submission.py` | format checks of the submission folder |

## Control loop (guess)

- Policy at `control.policy_hz` (50 Hz), physics at `control.sim_dt` (0.005 s), torque PD inside every physics step:
  `tau = kp (q_target - q) - kd qdot`, clipped to the actuator `ctrlrange`.
- Episode starts on frame 0 of the submitted motion (root pose + joints + joint velocities).
- Fall = torso height more than 0.25 m off the reference, or pelvis below 0.3 m.
- Score = 100 x survival x exp(-mean |q - q_ref| / 0.1).

## Submission

`submission/policy.onnx` + `submission/motion.npz`, nothing else.

```bash
python eval/check_submission.py --spec spec/<variant>.json --dir submission/
python eval/evaluate.py --spec spec/<variant>.json --onnx submission/policy.onnx --motion submission/motion.npz
```
