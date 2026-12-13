# motion_clean: check and repair a reference clip before training

```bash
# report only
python tools/motion_clean/clean_motion.py --robot g1_23 --csv clip.csv --report clean.json
# fix (each step opt-in; applied in the order smooth, speed, limits, slide, trim)
python tools/motion_clean/clean_motion.py --robot g1_23 --csv clip.csv \
    --fix smooth,speed,limits,slide --out clip_clean.csv
# inside the pipeline (opt-in, off by default)
CLEAN=report pipeline/new_clip.sh clip.csv ...
CLEAN=smooth,speed,limits,slide pipeline/new_clip.sh clip.csv ...
```

Needs MuJoCo + the robot MJCF (joint ranges, foot FK). Defaults are NUBNIB
paths (`DEFAULT_XML` in the script); elsewhere pass `--xml`. Thresholds:
`--set name=value` (see `Thresholds`). Exit 3 = tilt / low-root flags remain.

Findings on our clips (2026-12-11, report mode):

| clip | robot | hard flags | other |
|---|---|---|---|
| walk1 | g1_29 | none | stance feet ok (median 0.04 m/s) |
| walk1 IK | g1_23 / r1 | tilt 46.6 / 47.9 deg at 148.4-148.6 s | 0.2 s spike, 1.6 deg over the 45 deg line |
| dance1 | g1_29 | tilt + low root 106-107.9 s, 115-116.5 s | one 32 rad/s shoulder frame at 102.3 s |
| dance1 IK | g1_23 | + tilt 21.0, **31.3-32.0**, 35.2 s | IK adds the ~31 s problem |
| dance2 | g1_29 | tilt 27.5, 32.6 s; low root 93.3 s | 16 joint-speed blips (wrists, up to 29 rad/s) |
| walk2 IK | g1_23 / r1 | ~30 tilt segments 46-65 s (up to 72 deg) | G1-29 source has only low root 178.6 s |
| dance_pexels_mp | g1_29 | none | feet skate (stance median 0.15 m/s, 18 m/min): MediaPipe path fixes root x/y |
| dance_pexels_gmr, routine_a | g1_29 | none | clean |

`slide` takes the Pexels MediaPipe clip from 0.15 to 0.06 m/s; dance2 with
`smooth,speed,limits,slide` loses all joint-speed/range flags (mean joint
change 0.007 rad, p99 0.05 rad). No cleaned clip has been trained yet.
