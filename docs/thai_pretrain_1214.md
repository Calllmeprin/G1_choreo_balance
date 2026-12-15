# Thai-dance pre-training, 14 Dec 2026 (all results are simulation only)

## Short version
- Six clips trained (4 planned + crossed-leg + all five chained). Most runs survive 64/64 at 1x push.
- **Survival hides wrong motion.** Training ends an episode only on *height* errors (0.25 m), so a policy
  can keep both feet down (first single_leg) or never cross its legs (cross_leg, medley) and still "survive".
- `FEET_Z_TERM=0.12` + two rounds (3000 iters) gets a real foot lift. No tested fix for crossing.
- None of these load into the organizers' 80-input layout (ours is 130). Use them for lessons and
  timing, not as a direct warm start.

## Clips (`tools/thai_motions/make_thai_motions.py`)
Hand-written keyframes (arms, pelvis height, foot poses, weight shift), minimum-jerk blend, mink IK with
planted feet and centre of mass over the support foot. Native G1-23 CSV, 50 fps.
`thai_slow_arms` 32.5 s, `thai_deep_knee` 36 s, `thai_single_leg` 36 s, `thai_long_hold` 34.5 s,
`thai_cross_leg` 39.5 s (legs come within about 1 mm in the reference), `thai_medley` = all five chained.
All pass prep lint; the generator reports no self-contact and joints inside limits.

**Licence:** the clips use no mocap, video or SMPL. But every run except `medley_scratch` is warm-started
from dance1 `model_7200`, which was trained on LAFAN1 (CC BY-NC-ND). Only `medley_scratch` is free of it.

## What breaks on slow, balance-heavy motion
- Lint only catches glitches (low root, tilt, speed); it says nothing about balance or support.
- `EVAL_MAX_S` defaults to 20 s and would cut these clips; the queue sets it.
- No reward assumes stepping. Velocity rewards are nearly flat during holds; only action rate penalizes tremor.
- Terminations: foot and hand **z** only, 0.25 m. A 0.22 m foot lift can be skipped for free; x/y is never enforced.
- `FEET_Z_TERM` (new, `pipeline/train_hooks.py`, opt-in, training only). After 1500 iters: lifts, but falls
  every time. After 3000: lifts fully and survives. No reward weight was changed.
- A tighter lift also made it jerkier: `single_leg_r2` fails our `ness` smoothness gate (action rate, jerk,
  joint-limit margin) while surviving.

## Results (final checkpoint; survival n=64; matrix = `docs/eval_matrix_1214.md`)
| run | iters | 1x / 2x push | matrix nominal / mean / min (PROXY) | combined_hard survival | motion check |
|---|---|---|---|---:|---|
| dance1 model_7200 (baseline, own clip) | - | - | 67 / 65 / 34 | 0.30 | - |
| deep_knee | +1500 | 100 / 98 | 68 / 66 / 47 | 0.70 | - |
| **deep_knee_r2** | +3000 | 100 / 95 | 75 / 72 / 61 | 0.90 | - |
| long_hold | +1500 | 100 / 98 | 71 / 67 / 35 | 0.35 | - |
| slow_arms | +1500 | 100 / 98 | 77 / 73 / 41 | 0.45 | - |
| single_leg | +1500 | 100 / 98 | 56 / 54 / 37 | 0.40 | does not lift |
| single_leg_feet | +1500 | 0 / 0 | 13 / 12 / 7 | 0.00 | lift 0.90, falls |
| **single_leg_r2** | +3000 | 100 / 83 | 63 / 60 / 26 | 0.15 | lift 1.07 |
| cross_leg | +1500 | 100 / 98 | 48 / 47 / 25 | 0.25 | does not cross |
| medley_scratch | 2500 | 100 / 100 | 60 / 58 / 10 | 0.00 | no lift, no cross |

Round 2 changed two things at once (more iterations and foot friction 0.2-0.7), so the gain cannot be
credited to either one.

## 30-seed safety (screen/ in each run; `tools/thai_motions/summarize.py`)
Both profiles `ness` and `prince`. Failures below are smoothness gates, not falls (except single_leg_feet).

| run | best checkpoint | ness | prince |
|---|---|---|---|
| deep_knee_r2 | model_10198 | pass with warnings | pass with warnings |
| deep_knee | model_8699 | pass with warnings | pass with warnings |
| long_hold | model_8699 | pass with warnings | pass with warnings |
| slow_arms | model_8699 | pass with warnings | pass with warnings |
| cross_leg | model_8699 | pass with warnings | pass with warnings |
| single_leg (no lift) | model_8600 | pass with warnings | pass with warnings |
| single_leg_r2 (lifts) | model_10198 | FAIL (smoothness) | pass with warnings |
| medley_scratch | model_2200 | pass with warnings | pass with warnings (later checkpoints fail `ness` push_1x action rate) |

Checkpoints: `runs/thai_pretrain_1214/run_<name>/train/model_<N>.pt`, ONNX in `run_<name>/export/` (final)
or `run_<name>/screen/model_<N>/export/`. Backup: `~/backup_thai_1214/`.

## Plan for the 4090 VM, 15 Dec (ranked; times are estimates unless marked measured)
| # | step | time |
|---|---|---|
| 1 | SSH in, install, smoke test | ~20 min (docker install measured 17 min on 13 Dec, another machine) |
| 2 | interface.json -> 80-input obs layout; run runner.py on any exported policy | 30-60 min |
| 3 | reference JSON -> CSV, lint, look at it (which feet lift or cross?) | 30 min |
| 4 | train from scratch in the 80-input layout, overnight | measured: 2500 iters = 46 min on the 5070 laptop (130 obs) |
| 5 | runner.py on checkpoints; submit a safe one early | 20 min |
| 6 | if the clip lifts a foot: second round with `FEET_Z_TERM=0.12` | ~1-2 h |
| 7 | matrix (`--obs_spec`) to pick the final checkpoint | 5 min per policy |

Assumed, not verified: that 80 inputs can be trained as easily as 130 (it probably lacks state estimation);
4090 speed; that the organizers' fall rule resembles ours; clip length and rate. Warm start across input
widths needs input-layer surgery, which is not written.

## Verified / not verified
Verified in sim: clip lint, training runs, survival, safety screen, matrix, foot lift and crossing.
Not verified: organizers' runner.py, 80-input export, scoring formula, anything on a real robot.

## Warm start into another input layout (`tools/adapt_obs_ckpt.py`)
```bash
~/mujoco_playground/.venv/bin/python tools/adapt_obs_ckpt.py --ckpt model_7200.pt --src default \
    --dst robots/kits/<organizer>.yaml --out warm.pt
KIT_SPEC=robots/kits/<organizer>.yaml pipeline/new_clip.sh clip.csv 1500 warm.pt
```
It matches input columns by quantity, keeps their weights and statistics, zero-initialises new ones, and
self-checks that the action is unchanged when the matched inputs are equal and dropped ones sit at their mean.
- Matching is by term name and joint order **of our training layout**; the organizers' order, scales and
  defaults are handled by the export adapter, not here.
- Without fine-tuning it is not usable: model_7200 rewritten to assumed80_A or _B falls after 2.6 s / 1.8 s.
  It loses the reference and state-estimation inputs it relied on. A target with a reference term that the
  source never saw starts with zero weight on it and has to learn it.
- Whether it trains faster than from scratch is being measured (run `assumed80_B_warm`); do not assume it.

## Night run, 15 Dec: GUESSED 80-input layouts (from scratch unless said; not the organizers' spec)
A = joint pos, joint vel, last action, gyro, gravity, phase (77). B = joint pos, joint vel, reference joint pos,
gyro, gravity (75). Survival n=64 at 0x/1x/2x push. "reach" = share of the reference foot displacement
performed (`tools/thai_motions/pose_check.py`; model_7200 on dance1 scores 0.77).

| run | iters | minutes | survival | reach |
|---|---:|---:|---|---:|
| assumed80_A dance1 | 3000 | 53 | 100 / 100 / 100 | 0.14 |
| assumed80_B dance1 | 3000 | 53 | 100 / 98 / 80 | 0.23 |
| A latency fine-tune (0-50 ms) | +1500 | 29 | 100 / 100 / 98 | 0.14 |
| B warm from converted model_7200 | 1500 | 29 | 100 / 44 / 2 | 0.20 |
| A medley (179 s clip) | 3000 | 67 | 0 (falls at 25 s without push) | - |
| B medley | 3000 | 66 | 0 (falls at 81 s) | - |
| A generalist (169 s) | 3000 | 65 | 0 (falls at 101 s) | - |

- Latency, 20 seeds with 1x pushes at 0/20/35/40/50 ms: A 20/20 everywhere; fine-tuned A 19/20 at 50 ms.
- **Survival here does not mean the dance is performed:** the guessed-layout policies hardly move their feet.
- One hour is not enough for a three-minute clip from scratch.
- The converted-checkpoint warm start loads and trains, but showed no clear gain (one run, one seed).
- Not run for these: 30-seed safety gate, eval matrix.

## Day run, 15 Dec: foot terminations on guessed layout B
`FEET_Z_TERM=0.12 FEET_XY_TERM=0.15`, from scratch. The real interface (80 obs, 23 actions, 40 Hz) arrived
the same morning, so these layouts are obsolete; only the training lesson carries over.

| run | iters | reach | note |
|---|---:|---:|---|
| B dance1, no foot terms (night) | 3000 | 0.23 | survives |
| B dance1 + foot terms | 3000 | 0.45 | falls in the pose rollout |
| B deep_knee + foot terms | 2500 | 0.80 | no fall in the pose rollout, median foot error 4.7 cm |
