# tools/retarget: G1-29 clip -> G1-23 / R1 by whole-body IK

## Why

Until now a G1-23 or R1 clip was a G1-29 clip with columns dropped
(`robots/robot_config.map_csv_columns`, "column drop"). G1-23 has no waist
roll/pitch and no wrist pitch/yaw; R1 has no waist pitch and no wrist
pitch/yaw. Whatever the source did with those joints is lost, so the torso
(the policy's anchor body, `motion_anchor_ori_b` in the obs) points somewhere
else, the hands move with it, and on R1 the shorter legs also make the feet
slide.

`robot_ik.py` retargets robot-to-robot instead: per frame it finds the target
robot pose whose torso orientation, feet pose, pelvis, knees, elbows and hands
match the G1-29 source (FK on the exact training MJCFs). The legs/pelvis take
over the missing waist pitch/roll. Joint limits are kept inside the
Playground's soft limits (90 % of range).

Why not GMR: there is no LAFAN1 BVH on this machine (only the G1-29 CSVs), and
GMR has no G1-23 or R1 target. Every source we have (LAFAN1 CSVs, GMR or
MediaPipe video output) is already a G1-29 CSV, so a G1-29 -> target IK covers
all of them. (GMR's fps-always-30 bug does not touch this step: the IK is per
frame and keeps the clip's frame rate.)

## Use

```bash
# in the pipeline (cached in runs/retarget_cache/):
ROBOT=g1_23 RETARGET=ik pipeline/new_clip.sh clip_g1_29.csv 3000
# half-way torso (less extra pelvis tilt, see below):
ROBOT=r1 RETARGET=ik RETARGET_TORSO_BLEND=0.5 pipeline/new_clip.sh clip_g1_29.csv 3000

# by hand:
python tools/retarget/robot_ik.py --robot g1_23 --in_csv clip.csv --out_csv clip_g1_23_ik.csv
python tools/retarget/compare.py  --robot g1_23 --src clip.csv --ik clip_g1_23_ik.csv
python tools/retarget/report.py   --out_dir runs/retarget_x clip1.csv clip2.csv:25   # batch + table
python tools/retarget/snapshot.py --robot r1 --src clip.csv --ik clip_r1_ik.csv --times 14,65 --out s.png
```

Needs `numpy` + `mujoco` (any venv that has them; the Playground venv does).
The MJCFs come from `tools/sim2sim/export_mjcf.py` and are cached in
`runs/mjcf/<robot>_mjcf/` (exported automatically on first use, needs the
Playground `ness-g23` checkout on `PYTHONPATH`). CPU only: ~10 s for a
4-minute clip.

Output is a native CSV for the target robot (7 + nj columns, robot's own size).
For R1 the Playground multiplies the root of every CSV by 0.9377 (meant for
G1-29 clips), so `prep_motion.py` now pre-divides native CSVs by
`motion_csv.root_scale` (new field in `robots/r1*.yaml`, checked against the
Playground's `CSV_ROOT_SCALE`). Verified: ref.npz root equals the IK CSV root
to 1e-6 m.

## Results (2026-12-11, all clips we have)

Full table: `docs/retarget/report_1211_table.md`. Errors are vs the G1-29
source scaled to the target's size. "drop" = what training used so far.

| clip | robot | torso err deg mean/p95 drop -> IK | R1 foot skate cm/s src/drop/IK | CoM cm drop -> IK |
|---|---|---|---|---|
| dance1 (132 s) | g1_23 | 13.0/24.0 -> 0.2/0.3 | | 1.5 -> 0.7 |
| dance1 | r1 | 12.0/22.6 -> 0.2/0.3 | 5.3/14.5/5.4 | 0.9 -> 0.5 |
| dance2 (226 s) | g1_23 | 15.5/29.0 -> 0.2/0.4 | | 1.8 -> 0.8 |
| dance2 | r1 | 14.4/28.7 -> 0.2/0.3 | 5.7/17.9/5.7 | 1.2 -> 0.5 |
| walk1 (261 s) | g1_23 | 7.0/16.1 -> 0.1/0.2 | | 0.8 -> 0.4 |
| walk1 | r1 | 4.1/12.5 -> 0.1/0.2 | 4.2/11.0/4.1 | 1.0 -> 0.6 |
| walk2 (238 s) | g1_23 | 14.4/29.4 -> 0.2/0.4 | | 1.5 -> 0.7 |
| walk2 | r1 | 13.2/29.0 -> 0.2/0.4 | 4.9/13.8/4.9 | 1.3 -> 0.4 |
| routine_a (84 s) | g1_23 | 7.5/18.6 -> 0.1/0.3 | | 0.9 -> 0.4 |
| routine_a | r1 | 6.3/17.1 -> 0.1/0.2 | 2.1/4.7/2.1 | 1.1 -> 0.5 |
| dance_pexels_mp | g1_23 | 13.8/27.4 -> 0.2/0.5 | | 1.6 -> 1.0 |

Reading it:
- **Every clip differs meaningfully.** Column drop tilts the torso > 10 deg on
  9-81 % of frames; p95 is 12-29 deg (29-30 deg = the G1 waist pitch limit:
  the LAFAN1 G1 retarget leans on the waist a lot). Worst: dance2, walk2
  (> 40 % of frames over 10 deg), then dance1. walk1 is the mildest.
- **R1 drop also skates**: feet slide 2.5-12 cm/s more than the source
  (LAFAN1 clips; leg proportions differ, the root is only scaled). IK
  matches the source.
  On G1-23 drop does not add skating (same legs).
- IK adds no jitter (joint speed p99 within ~0.7 rad/s of drop) and no limit
  violations (drop has 0-84 % of frames past a soft limit, IK 0 %).
- R1 hand error stays ~6 cm with both methods: R1's arms are a different
  shape, so the IK copies arm joint angles (arm pose relative to the torso)
  instead of chasing G1 hand positions. Torso/feet are the reliable metrics.

**Trade-off**: matching the torso without a waist means the pelvis tilts
more. Pelvis tilt peaks rise by ~20-30 deg (walk2 44 -> 72 deg, dance2 63 ->
89 deg), and `prep_motion` lint flags `tilted_root` on segments that drop
passed (walk2: 31 segments). That is the physically honest way a waist-less
robot makes the pose, but it may be harder to track. `RETARGET_TORSO_BLEND=0.5`
halves it (torso p95 ~15 deg on dance2/walk2, CoM error lowest of the three).
Which one trains better is an open question: next step is an A/B (drop vs
IK vs IK 0.5) on the same clip and iterations, judged by `safety_check` +
benchmark.

## Files

- `robot_ik.py`: IK core + CLI. Weights in `KEY_BODIES` (torso orientation
  3.0, feet 4.0 pos / 1.5 rot, hands 1.5, ...), posture pull to drop angles
  0.05, smoothness 0.02.
- `compare.py`: metrics for one clip (drop and IK vs source).
- `report.py`: batch over clips x robots, markdown table.
- `snapshot.py`: stick-figure side/front views (matplotlib, no GPU).
- `test_retarget.py`: root-scale round trip; synthetic waist bend recovered
  by IK (< 1 deg) and lost by drop (> 20 deg) on g1_23 and r1.

LAFAN1-derived outputs (IK CSVs, npz, stills) are CC BY-NC-ND material: keep
them out of this public repo (they live in `runs/`, git-ignored).
