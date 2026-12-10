# Audit: where the pipeline assumed a 29-DoF G1 (2026-12-10)

Goal: on 15 Dec the organizers announce G1 23-DoF or Unitree R1, a fixed observation set and an ONNX spec. This lists every robot assumption we found, what was moved into `robots/<name>.yaml`, and what still lives outside our repo.

## Moved into `robots/g1_29.yaml` (our repo)

| Was hard-coded in | What | Now |
|---|---|---|
| `pipeline/prep_motion.py` | `NUM_JOINTS = 29`, `NUM_COLS = 36`, CSV fps 30, `--output_fps=50`, pelvis lint threshold 0.45 m | `robot.nj`, `robot.csv_num_cols`, `motion_csv.input_fps`, `control_hz`, `lint.min_root_height_m`; new `--robot` flag |
| `pipeline/export_policy.py` | obs layout list with `2*29` etc.; joint names, default pose, kp, kd, effort limit, action scale imported from `mujoco_playground.robots.g1.sim.device` | read from the config; `deploy_spec.json` gains `robot`, `robot_config`, `config_vs_playground_mismatches` (export exits 5 if the config disagrees with the Playground) |
| `pipeline/_sim.py` | `ENV_ID = "G1WholeBodyTracking"` | `robot.env_id`; `load(..., env_id=)` |
| `eval/benchmark.py` | `--env` default `G1WholeBodyTracking` | default from the config |
| `pipeline/new_clip.sh` | `--env=G1WholeBodyTracking` | `ROBOT=<name>` env var (default `g1_29`), env id read from the config |
| docs / comments | obs widths 160 / 154, 29 actions, 50 Hz | `expected_actor_obs_dim` in the config, asserted by tests |

Robot selection: `ROBOT=<name or path>` (default `g1_29`), or `--robot` on the Python scripts.

## Proof that g1_29 behaviour is unchanged

- Existing tests: 22/22 pass before (on `local/overnight`) and after.
- New tests: `robots/test_robot_config.py` (21) and `tools/test_tools.py` (12). Two are the proof:
  - `test_g1_29_matches_playground_exactly`: every joint name, default pose, kp, kd, effort limit and action scale in the YAML equals the Playground constant with tolerance 0.0, plus control rate, sim dt, root and anchor body.
  - `test_matches_a_real_deploy_spec_from_before`: the YAML reproduces the `deploy_spec.json` that the old exporter wrote for `runs/dance2_subject1_1210_0441` (skipped on machines without that run).
- End to end on CPU (no GPU, no training): re-exported `dance2_subject1_1210_0441/model_3498.pt` with the new code. `deploy_spec.json` is identical except for the three new keys; ONNX output equals the old export bit for bit (max diff 0.0 on random obs); TorchScript parity 0.0.
- `prep_motion.py --lint_only` on that run's `ref.csv` gives the same lint report (plus a `robot` field).

## Bug found on the way: our ONNX was not a single file

`export_policy.py` (via rsl_rl / torch.onnx) wrote `policy.onnx` (14 KB) + `policy.onnx.data` (1 MB of weights). Copying only `policy.onnx`, which is what "a single ONNX file" means, gives a broken model. The exporter now embeds the weights (same outputs, verified) and `tools/validate_onnx.py` fails any model with external data. Existing exports can be fixed with `--write_single_file`.

## Still hard-coded OUTSIDE our repo (MuJoCo Playground, `ness-w1`)

These are what actually decide the robot in training. A new robot needs them changed in the Playground checkout (new device module + task or a parameterized task), and a new registered env id that goes into `robots/<name>.yaml`.

| File | Line(s) | Assumption |
|---|---|---|
| `tasks/whole_body/tracking/task.py` | 17-18 | imports `robots.g1.sim.device` and `scene` directly |
| same | 33-35 | `_CONTROL_TIMESTEP = 0.02`, `_SIMULATION_TIMESTEP = 0.005` |
| same | 41-83 | `ANCHOR_BODY_NAME = "torso_link"`, 14 `TRACKING_BODY_NAMES`, 4 `EE_BODY_NAMES` (incl. `*_wrist_yaw_link`), `COM_BODY_NAME`. G1 23-DoF has no wrist yaw link; R1 link names are unknown |
| same | 117-135, 198-199 | `NUM_JOINTS`, `KNEES_BENT_JOINT_POS`, soft limits, `ACTION_SCALE_VECTOR` as action scale/offset |
| same | 345-460 | actor/critic obs terms. Critic width 286 depends on the 14 tracked bodies. If the organizers fix different actor features, this is where they change |
| `robots/g1/sim/device.py` | all | joint list, actuator groups (kp/kd from armature), default pose, root body, `G1_XML_URI = menagerie unitree_g1/g1_mjlab.xml` |
| `tasks/whole_body/tracking/csv_to_npz.py` | 33, 124, 145 | always loads the G1 29 scene, and `nj = min(csv joints, model.nq - 7)` **silently truncates**: a 23-joint CSV fed to the G1-29 scene is written into the first 23 qpos slots with no error. `prep_motion.py` now refuses a CSV whose width does not match the selected robot, which guards this |
| `eval/benchmark.py` `_build_env` (our repo) | 356-358 | imports the tracking task's `mdp` / `reset` for push and metric injection; fine for any robot as long as the new env uses the same tracking task code |

## Warm start

Warm start only works when actor obs width and action dim are unchanged. Any change in joint count or obs features means training from scratch (critic is re-initialised anyway).
