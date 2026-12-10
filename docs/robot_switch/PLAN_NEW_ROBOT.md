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
