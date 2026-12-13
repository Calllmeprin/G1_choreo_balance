# Plan: training from scratch on a new robot (G1 23-DoF or Unitree R1)

All training numbers are **measured on G1 29-DoF** on the RTX 5070 Ti laptop, 4096 envs (`runs/timing_log.csv`, `runs/budget*_log.csv`, 2026-12-10). For a new robot they are a starting estimate until the 50-iteration smoke run gives the real throughput.

## Measured reference points (G1 29)

| Run | Wall time | Result (survival at push 0x / 1x / 2x, quick eval) |
|---|---|---|
| Throughput | 64.4-67.7 iters/min | |
| Smoke, 50 iters | 56 s (incl. startup) | no useful policy |
| **Scratch**, 500 iters, dance2 | 434 s (7.2 min) | 1.00 / 0.97 / 0.42 |
| Warm start, 500 iters, dance2 | 436-466 s | 1.00 / 1.00 / 0.61-0.91 |
| Warm start, 1000 iters | 904-931 s (15 min) | 1.00 / 1.00 / 0.92-0.95 |
| Quick eval (64 eps, 0/1/2x) | ~93 s | |
| Original policies, 3000 iters | ~45-47 min at this speed | README numbers |

Rule of thumb: iterations / 66 = minutes (500 -> 7.5 min, 1000 -> 15 min, 3000 -> 45 min).

## Day plan once the robot is announced

| # | Step | Estimate | Blocks |
|---|---|---|---|
| 1 | Fill `robots/starter_kit_template.yaml` from the kit; run `tools/check_interface.py` | 30 min | everything |
| 2 | Write `robots/<robot>.yaml` (joints, default pose, gains, obs list, onnx) | 30-60 min | 4-8 |
| 3 | Playground: device module + scene for the kit's MJCF, task body names (anchor, 14 tracked bodies, end effectors), register env id | G1-23: 2-4 h; R1: 4-8 h | training |
| 4 | Make the actor obs match the fixed features (task.py obs terms), if they differ from ours | 1 h if a subset/reorder; 3-6 h if new terms | training |
| 5 | Reference clips for the robot: G1-23 drop 6 columns from our 29-DoF CSVs (minutes); or a GMR target (G1-23 1-3 h, R1 3-6 h); `csv_to_npz` with the new scene (30 min) | see GMR_TARGETS.md | training |
| 6 | Smoke: 50 iters + export + `tools/validate_onnx.py --spec kit.yaml` | ~5 min | measures real iters/min and catches shape bugs before long runs |
| 7 | First scratch policy, 1000 iters | ~15 min (if speed holds) | |
| 8 | Quick eval + video | ~3 min | |
| 9 | Fix rewards / gains / clip if step 8 is bad, repeat 7-8 | 20 min per loop | |
| 10 | Final run, 3000 iters (overnight or while working on the next clip) | ~45 min | |
| 11 | Export, validate ONNX against the kit spec, submit source | 15 min | |

From announcement to the first scratch policy: roughly **4-6 h for G1 23-DoF** and **8-14 h for R1**, almost all of it steps 3-5, not GPU time. GPU time per useful policy is 15-45 min. Later clips on the same robot can warm start from our own new-robot checkpoint (same obs and action shape), 500 iters ~7.5 min.

Warm start from our G1-29 checkpoints is not possible for either robot (action dim and obs width change).

## What cannot be estimated until 15 Dec

- **Whether the fixed features include the reference motion at all.** Our policy is a motion tracker: 58 of its 160 inputs are the reference joint pose/velocity and 9 more are the reference torso. If the kit's features are proprioception plus a velocity or phase command, this is a different task (new rewards, not just a new robot) and the plan above does not hold.
- Throughput on the new robot (fewer joints may be a little faster; more contacts or bodies slower). Step 6 measures it in 1 minute.
- Iterations needed to converge, especially with organizer-chosen features we have not trained with.
- Whether the kit provides an MJCF compatible with the Playground loader (`mujoco_playground` mjlab-style XML, collision naming `*_collision`, foot geoms), and its PD gains / action convention (offset vs absolute vs torque).
- R1 specifics: DoF count (26 per secondary sources, variants 20/24 exist), joint names, link names, mass. None of this is verified.
- ONNX details: input/output names, batch dim, opset, whether they normalize observations themselves (our ONNX contains the normalizer; double normalization would break the policy).
- How the eval env scores policies (pushes? terrain? episode length?), which decides how much push robustness training is worth.

## G1 23-DoF prototype (done 2026-12-10, before the kit)

- **Model:** menagerie `g1_mjlab.xml` with 6 joints deleted (waist roll/pitch, both wrist pitch/yaw), so those links are welded at 0 rad, as on the real 23-DoF robot. Joint order = Unitree's 23-DoF DDS motor order (checked against `unitree_mujoco/unitree_robots/g1/g1_joint_index_dds.md`; reference copies in `~/src/unitree_assets/`). Body ids are unchanged, so the 14 tracked bodies keep their names; the hand body is `*_wrist_yaw_link` (official 23-DoF MJCF calls it `*_wrist_roll_rubber_hand`).
- **Playground:** branch `ness-g23` (patch in `patches/playground/ness-g23/`), switched by `G1_VARIANT=23`. Our code sets it from `robots/g1_23.yaml` (`playground_env`), and refuses to run if `G1_VARIANT` disagrees with `ROBOT`.
- **Clips:** 36-column G1-29 CSVs are accepted (`motion_csv.also_accept_robot: g1_29`); prep_motion drops the 6 columns by name.
- **Shapes:** actor obs 130 (124 with `NO_SE=1`), action 23.
- **Verified on CPU:** config matches the Playground; prep, 2-iteration training, quick eval, export, `validate_onnx.py --robot g1_23` all pass through `ROBOT=g1_23 pipeline/new_clip.sh`.
- **Run it:**
  ```bash
  git -C ~/mujoco_playground switch ness-g23     # or a worktree + PYTHONPATH
  ROBOT=g1_23 pipeline/new_clip.sh clip.csv 3000
  ```
- **Not yet known:** mass and inertia of the real 23-DoF hands (rubber hands vs the 29-DoF wrist links), and whether the kit's MJCF differs. Replace the model with the kit's when it arrives; the env var switch stays.

## Unitree R1: official MuJoCo model found (2026-12-10)

This replaces the "unverified, 26 DoF" note above and in GMR_TARGETS.md.

- **Source:** `unitreerobotics/unitree_mujoco`, `unitree_robots/r1/R1_C++.xml` + `scene.xml` + meshes (22 MB), added 2026-05-18, BSD-3-Clause. Local copy: `~/src/unitree_assets/unitree_mujoco` (sparse clone at `1eb6642`, also has `unitree_robots/g1/g1_23dof.xml`). An upper-body URDF (`unitree_ros/robots/r1_a5_description`, 13 joints incl. 2 head joints) also exists but has no legs.
- **DoF: 24 real** = legs 12 + waist roll, yaw + arms 5 x 2 (shoulder pitch/roll/yaw, elbow, wrist roll). The file has 29 actuated joints with **the same names as the G1-29**, but 5 of them (`waist_pitch`, both `wrist_pitch`, `wrist_yaw`) are dummies: range 0 0, on bodies floating at z = 20 m, only to keep the 29-slot DDS layout. Unitree's own `g1_23dof.xml` uses the same trick for its 6 missing joints. No head joints in the MJCF.
- **Size:** 28.9 kg, pelvis at 0.74 m standing (G1: 33-35 kg, 0.76 m). Torque limits 139 / 88 / 50 / 25 N·m, the same motor classes as G1 except no 5 N·m wrist motors.
- **Actuators in the file are torque motors** (`<motor>`), so our PD position actuators would be added in code, as `scene.py` does for G1.
- **What a Playground R1 device needs:** load this XML instead of `g1_mjlab.xml`, delete the 5 dummy joints and bodies, rename/flag collision geoms to the `*_collision` and foot regex convention, add IMU sensors, set armature/gains per joint, a standing keyframe, and the tracked-body list (no `*_wrist_yaw_link`: use `*_wrist_roll_link`). Joint names match the G1, so G1-29 CSVs can be mapped by name (drop 5 columns). Estimate 2-4 h, less than the 4-8 h above.

### R1 prototype (done 2026-12-10)

- `ROBOT=r1` -> `G1_VARIANT=r1` on Playground branch `ness-g23`. The scene code loads Unitree's MJCF through the Playground asset loader (`github:unitreerobotics/unitree_mujoco/...R1_C++.xml?commit=1eb6642`, cached in `~/mujoco_playground/.local/github.com_unitreerobotics_unitree_mujoco`, 32 MB; the cloud bundle must ship this cache for offline hosts), then: deletes Unitree's motors/sensors and the 5 dummy bodies, names the foot box + 4 spheres `{side}_foot1..5_collision`, replaces the other 13 collision meshes with capsules fitted to their bounding boxes, adds `imu_ang_vel`/`imu_lin_vel` on site `imu`, and adds our PD actuators.
- **Gains (assumption):** armature 0.01 for all joints (the file's default) -> kp 39.5, kd 2.5 at 10 Hz / damping ratio 2; effort limits 60 / 50 / 33 N·m from the joints' `actuatorfrcrange` (the motor `ctrlrange` says 139/88/50/25, but `actuatorfrcrange` is what clamps torque in Unitree's simulation). Replace with the kit's values.
- **Default pose:** the G1 bent-knee joint angles, root at 0.71 m (feet on the ground, by forward kinematics).
- **Clips:** G1-29 CSVs are mapped by joint name (drop waist pitch, wrist pitch/yaw; waist roll and yaw are kept), and the root position is scaled by 0.938 = R1/G1 pelvis-to-sole length, so feet stay on the ground and steps shrink with the legs.
- **Tracked hands:** `*_wrist_roll_link` (R1 has no wrist yaw link).
- **Shapes:** actor obs 135 (129 with `NO_SE=1`), action 24.
- **Verified on CPU:** config cross-check, `new_clip.sh` end to end (prep, 2-iteration training, quick eval, render, export), `validate_onnx.py --robot r1` passes. **Not verified:** that the R1 can learn to track a clip (needs a GPU run), and real R1 gains/armature.

### R1 with 26 DoF (head) (2026-12-10)

- **Why 24 vs 26:** Unitree lists R1 Basic/EDU as 26 DoF = legs 12 + arms 10 + waist 2 + **head 2**. Unitree's SDK agrees (`unitree_sdk2/example/r1/low_level/r1_ankle_swing_example.cpp`: `R1_NUM_MOTOR = 26`, motor order = our `r1` order, then `HEAD_PITCH = 24`, `HEAD_YAW = 25`; IDL slots 29, 30). The official MJCF (`unitree_mujoco`) welds the head to the torso (head meshes are plain geoms on `torso_link`, no joints), so it has 24.
- **No official 26-DoF full-body model file exists** in Unitree's public repos (checked `unitree_mujoco`, `unitree_ros`, `unitree_rl_gym`, `unitree_rl_lab`, `unitree_sdk2`, `unitree_sim_isaaclab`, `xr_teleoperate` on 2026-12-10). The upper-body URDFs `unitree_ros/robots/r1_a5_description/r1_a5.urdf` (13 joints) and `r1_a7` (17) have the head joints; `r1_air_description/R1_AIR.urdf` is the 20-DoF Air (no waist, no head, 4-DoF arms). The R1 developer page did not render for automated fetching.
- **`ROBOT=r1_26`** (`G1_VARIANT=r1_26`): the `r1` model plus `head_pitch_joint` (axis y, ±0.628 rad, 33 N·m) and `head_yaw_joint` (axis z, ±2.007 rad, 0.86 N·m) with origins and masses from `r1_a5.urdf` (BSD-3); the head mass (1.218 kg) is moved out of the torso so total mass stays 28.93 kg. Head inertia is approximated (5 cm sphere). G1 clips have no head, so the reference holds it at 0. Shapes: obs 145 (139 NO_SE), action 26. Verified on CPU: config cross-check, `new_clip.sh` end to end, `validate_onnx.py --robot r1_26`.
- **No retraining needed for the interface:** `tools/adapt_onnx_joints.py --from_robot r1 --to_robot r1_26` wraps a trained 24-joint policy so it takes the 26-joint observation and outputs 26 actions (head actions 0 = hold default). Same actions as the original on matching inputs (max |diff| 0). Example: `runs/r1_dance1_1210_1932_as_r1_26/policy.onnx` from the R1 dance1 policy. Not yet run closed-loop in MuJoCo (sim2sim).
- Unitree's SDK example gains for reference (not used): Kp legs 200, waist 300, arms 100 (wrist 50), head 50/10; Kd 3/5/2, head 2/0.1.
