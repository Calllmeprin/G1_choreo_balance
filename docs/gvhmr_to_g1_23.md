# Video -> G1 23-DoF CSV (GVHMR + GMR, then robot IK)

GMR has no G1-23 target. Retarget to G1-29 with GMR, then convert with `tools/retarget/robot_ik.py`.

```bash
# 1) GVHMR + GMR as before -> G1-29 CSV (36 columns, 30 fps)
# 2) G1-29 -> G1-23 (30 columns)
export G1_VARIANT=23 PYTHONPATH=~/mujoco_playground-g23
~/mujoco_playground/.venv/bin/python tools/retarget/robot_ik.py --robot g1_23 \
    --in_csv clip_g1.csv --out_csv clip_g1_23.csv
# 3) lint + train as usual
ROBOT=g1_23 pipeline/new_clip.sh clip_g1_23.csv 3000
```
- **Set `G1_VARIANT=23` and that `PYTHONPATH`.** Without them a fresh `runs/mjcf/g1_23_mjcf` is exported with
  29 joints, and `tools/retarget/report.py` then shows IK as no better than column drop. Delete that folder.
- Lost: waist roll and pitch, wrist pitch and yaw. IK makes the pelvis take over the torso orientation.

## Checked 15 Dec (10 Dec GMR outputs)
| clip | torso error mean / p95, column drop | with IK | lint | 40-iter training |
|---|---|---|---|---|
| tennis (10 s) | 18.5 / 35.7 deg | 0.3 / 0.7 deg | **fails**: tilted_root, fast_root_spin | runs with `FORCE=1` |
| pexels_6940477 (9 s) | 8.3 / 25.4 deg | 0.1 / 0.4 deg | ok | runs |

40 iterations only shows the file loads and trains, not that the motion can be learned.

## Not built: a native G1-23 target in GMR
Would need a 23-DoF MJCF in GMR and a copy of its G1 IK config with the wrist-yaw targets moved to the last
arm link. Expected to take a few hours with checking (estimate, not tried). Not needed while IK holds the torso.

GVHMR and SMPL-X are research-licensed. Ask the organizers before using them in a submission; `video2motion/`
is the licence-clean fallback.
