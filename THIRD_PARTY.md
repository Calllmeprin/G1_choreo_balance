# Third-party code, models and data

Disclosure for the Robot Coding Competition 2026 (15-18 Dec). Licenses were read
from each project's LICENSE file or package metadata on the training machine on
2026-12-10. Nothing in the "restricted" table is committed to this repository.

## Permissive (code we run or ship)

| Component | Used for | License |
|---|---|---|
| MuJoCo, MuJoCo Warp, Warp | simulation | Apache-2.0 |
| MuJoCo Playground (upstream `e8fd2fb` + `patches/playground/`) | G1 tracking task, training | Apache-2.0 |
| MuJoCo Menagerie `unitree_g1` model | robot MJCF | BSD-3-Clause (Unitree Robotics) |
| RSL-RL (`rsl-rl-lib`) | PPO, ONNX/TorchScript export | BSD-3-Clause |
| GMR (General Motion Retargeting) | SMPL-X -> G1 retargeting | MIT |
| MediaPipe Pose (`pose_landmarker_heavy`) | `video2motion/` pose estimation | Apache-2.0 |
| mink | `video2motion/` inverse kinematics | Apache-2.0 |

## Restricted (non-commercial / research-only / copyleft)

| Component | Where it enters | License | Effect on what we submit |
|---|---|---|---|
| **LAFAN1** motion capture (Ubisoft), G1 retarget from HF `lvhaidong/LAFAN1_Retargeting_Dataset` | reference clips `walk1_subject1`, `dance1_subject1`, `dance2_subject1`; **every checkpoint trained before 15 Dec** | CC BY-NC-ND 4.0 | Policies trained on it are derived from non-commercial data. Motion files are not redistributed (`.gitignore`). Ask organizers before submitting a LAFAN1-trained policy. |
| **GVHMR** (ZJU 3DV) | video -> SMPL-X (GVHMR + GMR path only) | educational, research and non-profit use only | Optional tool, not in the submission. Use `video2motion/` instead if the result must be clean. |
| **SMPL-X** body model (MPI) | GVHMR/GMR path only | SMPL-X model license (non-commercial research) | Same as GVHMR. Model files are never committed. |
| **Ultralytics** (YOLO, inside GVHMR's venv) | person detection in GVHMR | AGPL-3.0 | Only inside GVHMR's own environment, not linked into our code or the ONNX. |

## License-clean path

`video2motion/video_to_g1.py` (MediaPipe + mink, Apache-2.0) turns a video we
recorded or licensed into a G1 clip with no SMPL / SMPL-X and no research-only
weights. A policy trained from scratch on such clips (no warm start from a
LAFAN1 checkpoint) has no restricted inputs. The source video's own license
still applies (e.g. Pexels license for stock clips).

## Question for the organizers (to send before the preliminary deadline)

> Our pre-made checkpoints were trained on the LAFAN1 dataset (CC BY-NC-ND 4.0,
> Ubisoft). For the competition we use them only for training and evaluation,
> and we do not redistribute the data. Is a policy trained or warm-started from
> this data acceptable as a competition submission? If not, we will submit a
> policy trained only on our own video-derived motions.
