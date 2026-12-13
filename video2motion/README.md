# mp_retarget — license-clean video → G1 motion (fallback for GVHMR+GMR)

```
video.mp4 ──MediaPipe Pose (heavy)──► 33 metric 3D landmarks/frame
          ──smooth + robot axes──► mink IK on menagerie g1_mjlab.xml (same model as Playground)
          ──► CSV (root_pos, root_quat_xyzw, 29 joints @ 30 fps, LAFAN1 layout)
          ──► pipeline/new_clip.sh (lint, csv→npz, train, eval, video)
```

| Piece | License |
|---|---|
| MediaPipe + pose_landmarker_heavy.task | Apache 2.0 |
| mink, MuJoCo | Apache 2.0 |
| unitree_g1 MJCF (mujoco_menagerie) | BSD-3 (Unitree) |
| this script | ours |

No SMPL / SMPL-X, no research-only weights.

## Usage
```bash
cd ~/src/mp_retarget
MUJOCO_GL=egl .venv/bin/python video_to_g1.py --video in.mp4 --out ~/clips/name.csv --preview preview.mp4
cd ~/src/G1_choreo_balance && pipeline/new_clip.sh ~/clips/name.csv 500 <warm_start.pt>
```
About 16 s for a 10 s clip on CPU (MediaPipe + IK).

## Limits (vs GVHMR+GMR)
- **No global translation**: root x/y stay at 0 (MediaPipe world landmarks are hip-centred). Fine for dancing in place; walking clips will "moonwalk".
- Root height from the lowest foot (heel/toe), so jumps are only approximate.
- Heading is camera-relative; quick turns (back to camera) can snap the hip line → smoothed, but lint may still flag `fast_root_spin`.
- Wrists are held near zero (MediaPipe does not see wrist twist reliably).
- One person, full body in frame, fixed camera works best.
