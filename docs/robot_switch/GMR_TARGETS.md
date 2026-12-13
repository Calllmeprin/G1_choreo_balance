# Can GMR retarget to G1 23-DoF or Unitree R1? (checked 2026-12-10)

## Verified (read in the code)

GMR checkout `~/src/GMR` at `25f56db` (2026-10-23). `git ls-remote` confirmed this is upstream `YanjieZe/GMR` HEAD today, so nothing newer exists upstream.

- **No G1 23-DoF target.** `general_motion_retargeting/params.py` `ROBOT_XML_DICT` has `unitree_g1` -> `assets/unitree_g1/g1_mocap_29dof.xml` and `unitree_g1_with_hands` (43 DoF), nothing else for G1. `assets/unitree_g1/` contains only 29-DoF XML/URDF. Its README table lists Unitree's `g1_23dof` and `g1_23dof_rev_1_0` descriptions (legs 6x2, waist 1, arms 5x2), but the files are not shipped; only one 23-DoF mesh (`torso_link_23dof_rev_1_0.STL`) is.
- **No Unitree R1 target.** No `unitree_r1` anywhere. `galaxea_r1pro` is a **different robot** (Galaxea R1 Pro, wheeled, 24 DoF), not Unitree R1. Do not confuse them.
- **The GMR output format is robot-agnostic.** The `.pkl` has `root_pos (T,3)`, `root_rot (T,4, xyzw)`, `dof_pos (T, n_dof)`, `fps`. `scripts/batch_gmr_pkl_to_csv.py` writes `[root_pos, root_rot, dof_pos]` for any `n_dof`. Our `tennis_g1.pkl` has `dof_pos (311, 29)`.
- **A target needs:** an MJCF in `ROBOT_XML_DICT`, an IK config JSON per source format (`ik_configs/smplx_to_g1.json` maps 14 robot links: pelvis, torso_link, hip_roll, knee, toe, shoulder_yaw, elbow, wrist_yaw links, both sides), root name and a viewer distance in `params.py`. The README says new robots are added by sending the robot files to the author or opening an issue, so there is no plugin path to skip.
- **Our Playground converter is G1-29-only** (`csv_to_npz.py` loads the G1 scene and silently truncates other widths; see AUDIT.md).

## Inferred (not verified, check on 15 Dec)

- **G1 23-DoF, cheap route (no GMR change):** the 23-DoF joints are, by Unitree's table, a subset of the 29: no `waist_roll`, `waist_pitch`, `*_wrist_pitch`, `*_wrist_yaw`. Dropping those 6 columns from our existing 29-DoF CSVs (LAFAN1 or GMR output) gives 23-DoF clips in minutes. Cost: the torso can only yaw, so torso tilt in the reference is lost, and hand orientation is approximate. Must be checked against the organizers' joint order and the 23-DoF MJCF (joint names and the hand link name could differ, e.g. a `*_rubber_hand` link instead of `*_wrist_yaw_link`).
- **G1 23-DoF, proper route:** add `unitree_g1_23dof` to GMR: the 23-DoF MJCF (from the starter kit or `unitree_ros`), copy `smplx_to_g1.json` and replace the `*_wrist_yaw_link` entries with the 23-DoF hand link. Estimate 1-3 h including a visual check.
- **Unitree R1:** a new GMR target from scratch: MJCF (none found in menagerie or unitree_ros; a third-party URDF exists), new IK config with R1 link names and human-scale table. Estimate 3-6 h plus tuning, and the 2 head joints are not driven by SMPL-X body joints (set to 0). Public R1 specs are **unverified**: secondary sources say 26 DoF (legs 6x2, waist 2, arms 5x2, head 2), ~1.2 m, ~25-29 kg, and some variants list 20 or 24. Wait for the starter kit.

## What changes in our motion CSV / npz format

| Item | G1 29 (now) | G1 23 | R1 (unverified) |
|---|---|---|---|
| CSV columns | 7 + 29 = 36 | 7 + 23 = 30 | 7 + n (26?) |
| Column order | Playground `JOINT_NAMES` | the new robot's canonical order, must equal `joints` in `robots/<name>.yaml` and the kit's order | same |
| npz `joint_pos`, `joint_vel` | (T, 29) | (T, 23) | (T, n) |
| npz `body_*_w` | (T, 30 bodies, ...) from the G1 MJCF | (T, n_bodies of 23-DoF MJCF) | (T, n_bodies of R1 MJCF) |
| Converter | Playground `csv_to_npz` (G1 scene) | needs the scene for the new MJCF (parameterize `g1_scene` import) | same |
| Root height lint | 0.45 m (standing 0.76) | probably similar (same legs) | rescale: R1 is ~1.2 m vs G1 1.32 m |

The root (pos + xyzw quat) part and the 50 Hz resampling do not change.

Sources: [Unitree R1 page](https://www.unitree.com/R1), [CNX Software on R1](https://www.cnx-software.com/2025/07/30/5900-unitree-r1-is-an-ultra-lightweight-customizable-humanoid-robot/), [MYBOTSHOP R1 description package](https://www.docs.mybotshop.de/r1.html), [GMR repo](https://github.com/YanjieZe/GMR).
