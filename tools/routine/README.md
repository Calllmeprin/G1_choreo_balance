# Routines: chain clips into one show, check the seams

Judging = movement accuracy + continuity, final on a real robot. A routine is
several clips played as ONE reference motion that starts and ends in the
robot's default stance. The joins ("seams") are where continuity breaks first,
so the eval scores them separately.

## Build a routine

```bash
python tools/routine/chain_clips.py tools/routine/example_routine.yaml --out ~/clips/routine1.csv
```

Writes `routine1.csv` + `routine1.seams.json`. Format of the YAML is in the
docstring of `chain_clips.py`. What it does:

1. hold the default stance (Playground keyframe, pelvis 0.76 m) for `stance_hold_s`
2. min-jerk blend stance -> first clip (`stance_blend_s`)
3. each next clip is moved so it starts where the previous one ended (same
   x/y and heading), then a min-jerk blend of `blend_s` is inserted
4. blend back to stance, hold

## Train + evaluate it

```bash
DR=robust EVAL_MAX_S=0 pipeline/new_clip.sh ~/clips/routine1.csv 1000 <warm.pt>
```

`new_clip.sh` finds `routine1.seams.json` next to the CSV by itself (or pass
`SEAMS=path`). The report (`runs/<run>/report.md`) then has a "Seams" table:
falls that start at a seam, body error and action rate at seams vs. the rest.
Red flag if seam error is > 1.3x the rest or any fall starts at a seam: make
that blend longer or pick a different clip order.

## Interface for other tools (Prince's keyframe -> CSV + blend tool)

We do not need to share code, only files. Anything that produces these two
files plugs into the pipeline:

| file | content |
|---|---|
| `<name>.csv` | one row per frame, 30 fps (another rate: put `fps` in the sidecar, new_clip.sh passes it to prep_motion; or set `CSV_FPS`), no header. cols 0-2 pelvis position (m, world, z up), cols 3-6 pelvis quaternion **x, y, z, w**, cols 7.. joint angles (rad) in the order of `robots/g1_29.yaml` (36 columns for G1-29; G1-23 / R1 runs accept the same 29-joint CSV and map by name) |
| `<name>.seams.json` | `{"seams_s": [12.4, 30.1], "window_s": 0.5}`: time (s, from frame 0) of the centre of every join. Optional fields: `fps`, `duration_s`, `segments` (list of `{name, start_s, end_s}`) |

Rules that make a routine trainable and safe:

- first and last ~1 s = default stance (`default_pos` in `robots/g1_29.yaml`, pelvis
  height 0.76 m), so the real robot starts and stops from the pose it stands in
- no position jump between consecutive frames (the chained clip must be
  re-anchored, not teleported); blend >= 1 s between two different motions
- run `pipeline/prep_motion.py --lint_only` on it: low root / tilt / fast spin
  flags are where training fails first

## Smarter transitions (opt-in)

`match: {search_s: 2.0}`, `blend_s: auto`, `blend: hermite` (routine-wide or
per clip, details in the `chain_clips.py` docstring; example
`example_routine_smart.yaml`). `--compare` prints reference-side seam metrics
against the fixed 1 s min-jerk build. On routine_a: peak joint acceleration
inside the 3 clip-to-clip blends 113 / 80 / 72 -> 11 / 42 / 35 rad/s^2, root
speed peak 1.40 -> 0.08 m/s at the first join; ~6 s of material is dropped.
Not trained on yet. Without the new keys the output is byte-identical.
