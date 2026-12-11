# G1 Choreo-Balance

Measuring how accurately and how robustly a Unitree G1 humanoid, trained with reinforcement learning in MuJoCo Playground, reproduces reference motions (a walk and a dance clip) while being pushed.

Submission to the MIT Media Lab **Robot Coding Competition @ Bangkok 2026**. Everything below is measured in simulation, and every measured number in this README comes from a CSV in [`results/`](results/).

## Summary

- A policy trained to track a LAFAN1 walk clip stays upright in **30/30 episodes at pushes up to 1.5x the training level**, 29/30 at 2x and 24/30 at 3x (n = 30 episodes per level).
- A policy trained on a 20 s LAFAN1 dance clip survives 30/30 up to 1.5x, 28/30 at 2x and 16/30 at 3x (n = 30). It is less robust than the walk at the strongest pushes, but these are different motions, so we compare trends and not exact values.
- Tracking accuracy degrades gracefully: the mean body-position error grows from 4.4 cm to 5.5 cm for the walk and from 2.6 cm to 4.4 cm for the dance, between no pushes and 3x pushes.
- The weak spot of the walk policy is the torso's global position: it drifts away from the reference by about 10 cm even without pushes, and by about 49 cm at 3x pushes. We tried two reward changes aimed at this (see [Reward experiment](#reward-experiment)). Making the torso-position term narrower and heavier (`rootpos`) reduced the dance's torso error by 42–51% but increased the walk's by about 50–110%. Making it only heavier (`w1`) reduced the walk's torso error by 33–59% (0.10 m to 0.04 m without pushes). In this CPU benchmark each variant is one training seed, so this is a lead, not a settled result.
- A later GPU benchmark (480 episodes per level, see [GPU re-run](#gpu-re-run-480-episodes-per-level-two-training-seeds)) covers a second training seed for both motions and `w1` on the dance. The direction of the torso-error effects is the same in both seeds: `rootpos` makes the walk's torso error worse and the dance's better, and `w1` makes both better. GPU runs are not bit-reproducible, so those numbers are reported separately and not mixed with the CPU tables.

## Team and roles

| Who | What |
|---|---|
| Preeyapat Pongthawepath (KMITL, Robotics and AI) | Evaluation: benchmark design and implementation, metrics, figures, verification of every reported number, this repository |
| Waikoonnart Jariyasuthamkul (KMITL, Robotics and AI) | Reinforcement-learning training on GPU (RTX 5070 Ti Laptop), motion preparation, training logs |

## Portfolios

- Preeyapat Pongthawepath: [GitHub](https://github.com/Calllmeprin)
- Waikoonnart Jariyasuthamkul: [github.com/Nessilar01](https://github.com/Nessilar01)

## Why this project

The competition judges movement accuracy and continuity, balance, and team approach. We turned each criterion into a number that a reader can check.

| Judging criterion | What we measure | Metric |
|---|---|---|
| Movement accuracy | How closely the robot follows the reference motion | Body position error (m), joint position error (rad), torso position error (m) |
| Continuity | How smooth the control signal is | Action rate (mean squared change between consecutive actions) |
| Balance | Whether the robot stays upright when pushed | Survival rate under pushes of 0 to 3x the training strength, with 95% confidence intervals |
| Team approach | Clear split between training and evaluation, reproducible hand-off | Training configs and checksums from the trainer, an independent benchmark from the evaluator |

## Pipeline

```
LAFAN1 retargeted CSV (30 fps, G1 joint angles)
        |  csv_to_npz (50 fps)
        v
reference motion (.npz)  --->  RL training (MuJoCo Playground, G1WholeBodyTracking, RSL-RL)
        |                                  |
        |                                  v
        |                          checkpoint (.pt)
        v                                  |
        +------------>  eval/benchmark.py <-+     pushes of 0x ... 3x
                              |
                              v
              results.csv + figures (PNG/PDF)
```

A checkpoint is tied to the motion it was trained on, so every benchmark runs a checkpoint against its own reference motion.

## What was trained

Training was done by the teammate with the MuJoCo Playground defaults (reward weights and terminations are **not** tuned).

| Run | Reference motion | Iterations | Notes |
|---|---|---|---|
| walk baseline | `walk1_subject1` (LAFAN1) | 3000 | `model_2999.pt` |
| dance20s baseline | first 600 rows (0 to 20 s) of `dance1_subject1` (LAFAN1), 999 frames at 50 fps | 3000 | `model_2999.pt` |

Checksums (sha256) of the files the results depend on:

| File | sha256 |
|---|---|
| walk `model_2999.pt` | `2961c84e6ee4106c8471cbf99ab7dcec9f55fcc50dafed5387af95094cfb64db` |
| walk `rootpos` `model_2999.pt` | `ba6268631a9738daf2fbf4bb86231c77ecf8c865b0c5db68c265a2b83806d936` |
| walk `w1` `model_2999.pt` | `870af4b9db3abb02603b598fe460bc2740ff4f157de965624c731325175a024c` |
| walk motion `walk1_subject1.npz` | `b49683dea1c48e07983e6d666f5e25239e57e2aefbad8ec8fd6cb454aa260a5b` |
| dance20s `model_2999.pt` | `6671ab091c85a75fad3b64ebb26db0b1eba4983ad3166b6df12ac6c10cc6ba43` |
| dance20s motion `dance1_first20s.npz` | `9416cc58ebc89bcf6b62c3aeaa28ed0683b4b46ce801f149f3f9f7de89637f09` |

Common settings: task `G1WholeBodyTracking`, 4096 parallel environments, seed 0, MuJoCo Playground commit `e8fd2fb4b0372960b0fa785e08c31f1e0960b44e` (the teammate's checkout has a locally modified `uv.lock`), trained on an RTX 5070 Ti Laptop GPU (12 GB). During training the simulator randomizes pushes, observation noise, start state, torso center-of-mass offset and foot friction (0.3 to 1.2).

## Benchmark

`eval/benchmark.py` loads a checkpoint, rolls it out against its reference motion and records the metrics below. It does not modify the MuJoCo Playground repository.

**Protocol**

- Every episode starts at frame 0 of the reference, with observation noise, random start states and training pushes switched off (the environment's evaluation mode). The one randomization that stays on is the torso center-of-mass offset and foot friction (0.3 to 1.2), which the environment draws once when it is built. The draw uses a fixed seed, so every push level and every checkpoint share the same one (see Limitations).
- Episodes last 10 s (walk) or 19 s (dance20s, a clip of about 20 s).
- Pushes use the same mechanism as training: a random velocity change applied to the torso every 1 to 3 s, drawn uniformly from the training ranges (up to 0.5 m/s in x and y, 0.2 m/s in z, 0.52 rad/s in roll and pitch, 0.78 rad/s in yaw). The **push scale** multiplies these ranges, so 1x is the training level and 3x is three times stronger than anything seen in training.
- Episodes at a given scale use seeds `seed + i`, so the push sequences are the same for every checkpoint.
- When two checkpoints are compared, tracking errors are averaged only over the seeds on which **both** survived, so neither is favored by which episodes it happens to fall in.

**Metrics**

| Metric | Definition |
|---|---|
| Survival | An episode survives if it reaches its time limit without a termination. A termination is: torso height error above 0.25 m, torso tilt error above the threshold, or a hand or foot height error above 0.25 m |
| Survival interval | Wilson 95% confidence interval over episodes |
| Body position error | Mean over tracked bodies of the Euclidean distance to the reference, in the robot's yaw-aligned frame (m) |
| Joint position error | L2 norm over joint angles of the difference to the reference (rad) |
| Torso (anchor) position error | Euclidean distance between the robot torso and the reference torso in the world frame (m) |
| Action rate | Mean squared L2 norm of the change between consecutive actions (same definition as the training penalty) |

Tracking errors are averaged over the whole episode and over **surviving episodes only**. Unit tests for the survival accounting, interval and CSV round trip are in `eval/test_benchmark_logic.py`.

## Results

### Walk (baseline), n = 30 episodes per push level

Source: [`results/walk_baseline_n30/results.csv`](results/walk_baseline_n30/results.csv). Rounded values.

| Push scale | Survived | Survival (95% CI) | Body pos. err. (m) | Joint pos. err. (rad) | Torso pos. err. (m) | Action rate |
|---:|---:|---:|---:|---:|---:|---:|
| 0x | 30/30 | 1.00 (deterministic) | 0.044 | 0.89 | 0.10 | 0.31 |
| 0.5x | 30/30 | 1.00 [0.89, 1.00] | 0.044 | 0.89 | 0.11 | 0.33 |
| 1x | 30/30 | 1.00 [0.89, 1.00] | 0.045 | 0.90 | 0.15 | 0.41 |
| 1.5x | 30/30 | 1.00 [0.89, 1.00] | 0.046 | 0.91 | 0.21 | 0.52 |
| 2x | 29/30 | 0.97 [0.83, 0.99] | 0.048 | 0.94 | 0.29 | 0.67 |
| 3x | 24/30 | 0.80 [0.63, 0.90] | 0.055 | 1.00 | 0.49 | 1.07 |

![Walk survival](results/walk_baseline_n30/survival_vs_push.png)
![Walk tracking](results/walk_baseline_n30/tracking_vs_push.png)

### Dance, 20 s clip (baseline), n = 30 episodes per push level

Source: [`results/dance20s_baseline_n30/results.csv`](results/dance20s_baseline_n30/results.csv). Rounded values.

| Push scale | Survived | Survival (95% CI) | Body pos. err. (m) | Joint pos. err. (rad) | Torso pos. err. (m) | Action rate |
|---:|---:|---:|---:|---:|---:|---:|
| 0x | 30/30 | 1.00 (deterministic) | 0.026 | 0.47 | 0.06 | 0.25 |
| 0.5x | 30/30 | 1.00 [0.89, 1.00] | 0.027 | 0.47 | 0.07 | 0.26 |
| 1x | 30/30 | 1.00 [0.89, 1.00] | 0.028 | 0.49 | 0.11 | 0.33 |
| 1.5x | 30/30 | 1.00 [0.89, 1.00] | 0.031 | 0.52 | 0.17 | 0.49 |
| 2x | 28/30 | 0.93 [0.79, 0.98] | 0.035 | 0.57 | 0.24 | 0.70 |
| 3x | 16/30 | 0.53 [0.36, 0.70] | 0.044 | 0.66 | 0.42 | 1.30 |

![Dance survival](results/dance20s_baseline_n30/survival_vs_push.png)
![Dance tracking](results/dance20s_baseline_n30/tracking_vs_push.png)

### Does the torso drift over time? (walk, no pushes)

Source: `results/drift_5s`, `results/drift_10s`, `results/drift_20s` (10 episodes each).

| Episode length | Mean torso position error (m) |
|---:|---:|
| 5 s | 0.080 |
| 10 s | 0.101 |
| 20 s | 0.126 |

Assuming the first seconds of each run are identical, the implied average error per window is about 0.08 m for 0 to 5 s, 0.12 m for 5 to 10 s and 0.15 m for 10 to 20 s. The error rises quickly at the start and then keeps creeping up slowly. It does not grow in proportion to time.

## Findings

1. **Balance holds well beyond the training push strength.** No falls in 30 episodes up to 1.5x for either motion. At 3x the walk survives 80% of episodes and the dance 53%.
2. **The dance is the more fragile motion at high push levels.** Its confidence interval at 3x (0.36 to 0.70) does not overlap the 1.5x interval (0.89 to 1.00). The two motions differ in content and length, so we read this as a trend and not as a like-for-like ranking.
3. **Pose accuracy degrades gradually.** For the walk, body error rises by about 1 cm and joint error by about 12% at 3x. For the dance the body error rises from 2.6 to 4.4 cm (about 1.7x) while the policy still survives every episode up to 1.5x.
4. **Where the torso ends up and how hard the controller works change the most.** From 0x to 3x the walk's torso position error grows about 5x and its action rate about 3.5x. The dance shows the same direction (about 7x and 5x).
5. **The torso offset on the walk responds to the reward weight (one training seed each, not settled).** In the default reward, the term that penalizes the torso's world position has a width of 0.3 m and a weight of 0.5, so a 10 cm offset still earns about 89% of that term, while the body-pose terms are relative to the robot's own torso and do not penalize a global offset. Doubling only the weight (`w1`) cut the walk's torso error from 0.10 m to 0.04 m without pushes. Also halving the width (`rootpos`) made it worse (0.21 m), which is consistent with a narrow term giving little pull-back once the torso is far from the reference, but we did not test that. The GPU (`warp`) benchmark gives somewhat different values than the CPU backend (different per-world randomization and a larger sample), so we report it in its own section ([GPU re-run](#gpu-re-run-480-episodes-per-level-two-training-seeds)) and do not compare CPU and GPU numbers directly.
6. **Training curves are not a survival rate.** The trainer samples start frames adaptively toward hard parts of the motion, so training `mean_episode_length` is not a survival rate, and training episode length and training error are not comparable with this benchmark, which always starts at frame 0.

### Reward experiment

The teammate trained a second policy per motion with a changed reward for the torso's world position: width 0.3 m to 0.15 m and weight 0.5 to 1.0 (`rootpos`; branch `ness-tuned`, commit `a64988cd4c55981fca99331339a5e91d83e31a52`). Everything else is identical. For the walk we also evaluated a weight-only variant (`w1`: weight 0.5 to 1.0, width unchanged at 0.3 m; branch `ness-w1`, commit `a475ac3`). `w1` was also trained for the dance, but only benchmarked on the GPU (see [GPU re-run](#gpu-re-run-480-episodes-per-level-two-training-seeds)); the CPU dance benchmark takes about two hours per checkpoint. The tables in this section are CPU results with training seed 0. We evaluated each `rootpos` checkpoint against its default (`baseline`) checkpoint with the same benchmark (n = 30, same push sequences). Means below are over the seeds where both survived (`paired.csv`): 30 of 30 up to 1.5x, 29 (walk) and 27 (dance) at 2x, and only 23 (walk) and 12 (dance) at 3x.

| Metric (paired mean) | Walk, change vs baseline | Dance, change vs baseline |
|---|---|---|
| Torso position error, 0x | 0.10 m to 0.21 m (about 2x worse) | 0.059 m to 0.033 m (44% better) |
| Torso position error, 1x | 0.15 m to 0.27 m (1.7x worse) | 0.114 m to 0.056 m (51% better) |
| Torso position error, 3x | 0.49 m to 0.80 m (1.6x worse) | 0.43 m to 0.25 m (42% better) |
| Body position error, 0x | 0.044 m to 0.041 m (7% better) | 0.026 m to 0.029 m (13% worse) |
| Joint position error, 0x | 0.89 rad to 0.75 rad (15% better) | 0.47 rad to 0.50 rad (8% worse) |
| Action rate, 1x | 0.41 to 0.31 (23% lower) | 0.33 to 0.41 (23% higher) |
| Survival at 3x (not paired) | 24/30 to 28/30 | 16/30 to 19/30 |

#### Walk: default vs width and weight vs weight only

Paired means over the seeds where all three checkpoints survived (`results/walk_w1_n30/paired.csv`): 30 at 0x to 1x, 29 at 1.5x and 2x, 19 at 3x.

| Metric (paired mean) | baseline | rootpos (width 0.15, weight 1.0) | w1 (width 0.3, weight 1.0) |
|---|---|---|---|
| Torso position error, 0x (m) | 0.10 | 0.21 | **0.04** |
| Torso position error, 1x (m) | 0.15 | 0.27 | **0.09** |
| Torso position error, 3x (m) | 0.46 | 0.71 | **0.31** |
| Body position error, 0x (m) | 0.044 | 0.041 | **0.039** |
| Joint position error, 0x (rad) | 0.89 | 0.75 | **0.63** |
| Action rate, 1x | 0.41 | **0.31** | 0.39 |
| Action rate, 3x | 0.99 | **0.99** | 1.32 |
| Survival at 3x (not paired) | 24/30 | **28/30** | 23/30 |

- **`w1` has the lowest tracking errors at every push level** and does not show the walk's torso problem. Its torso error is 33% to 59% below the baseline's, depending on the push level.
- **`w1` is not smoother or more robust.** Its action rate at 3x is higher than the baseline's, and its survival at 3x (23/30, interval 0.59 to 0.88) is not different from the baseline's (24/30). `rootpos` has the lowest action rate and the highest survival at 3x (28/30), but its intervals still overlap the others'.
- **So there is a trade-off between the two variants on the walk:** accuracy (`w1`) against smoothness and survival at the highest pushes (`rootpos`). The survival differences are within what one or two falls can produce.

#### Walk and dance with `rootpos`

What we can say:
- **The change helps the dance and hurts the walk for the torso position.** The effect on the torso is large and has the same sign at every push level for each motion. The sign flips between the two motions.
- **The trade-off elsewhere is also motion dependent.** On the walk the pose terms improve slightly, on the dance they get slightly worse.
- **Survival is not clearly different.** All 3x intervals overlap (walk 0.63 to 0.90 vs 0.79 to 0.98, dance 0.36 to 0.70 vs 0.46 to 0.78).

What we cannot say:
- Why the width effect flips between motions. A narrower kernel gives little pull-back once the torso is far from the reference (the walk drifts more), which could explain the walk, but we have not tested it.
- From the CPU benchmark alone, whether weight-only also helps the dance, or whether the effects are more than training-seed noise. The GPU re-run below answers part of this: `w1` also lowers the dance's torso error, and a second training seed shows the same directions. Two seeds are still a small sample.

The training-time metrics the teammate logged agree in direction with these results for the torso position (walk worse, dance better), but they are measured on adaptive start points and are not benchmark results.


## GPU re-run (480 episodes per level, two training seeds)

The teammate ran the same `eval/benchmark.py` on the GPU (`--impl=warp --device=cuda:0 --nworld=16 --repeats=30`, seed 0), which gives 16 worlds × 30 repeats = 480 episodes per push level. This covers all three variants (`baseline`, `rootpos`, `w1`) for both motions and for two training seeds (0 and 1). Sources are in [`results/gpu/`](results/gpu/).

**Read these numbers with three caveats:**

- **Not bit-reproducible.** Running the same dance seed-0 benchmark twice gave slightly different values (baseline survival at 3x: 60.6% then 63.7%; torso errors agree to within about 1 cm). Differences of a few percentage points between GPU runs are noise.
- **Not comparable with the CPU tables.** The worlds draw their own friction and center-of-mass values, so the GPU runs average over more physical settings than the CPU run, which uses one draw.
- **Not paired.** Tracking errors are averaged over each policy's own surviving episodes. The Wilson intervals also assume the 480 episodes are independent, which we have not checked for episodes that share a world.

### Torso position error and survival at 3x

Torso error (m) at 0x / 1x / 3x pushes; change vs `baseline` of the same seed in brackets.

| Motion, training seed | `baseline` | `rootpos` | `w1` |
|---|---|---|---|
| Walk, seed 0 | 0.098 / 0.153 / 0.464 | 0.224 / 0.286 / 0.737 (+59 to +129%) | 0.045 / 0.088 / 0.278 (−40 to −54%) |
| Walk, seed 1 | 0.066 / 0.124 / 0.450 | 0.231 / 0.308 / 0.853 (+89 to +249%) | 0.040 / 0.082 / 0.303 (−33 to −39%) |
| Dance, seed 0 | 0.054 / 0.108 / 0.421 | 0.033 / 0.055 / 0.249 (−38 to −49%) | 0.042 / 0.076 / 0.302 (−22 to −29%) |
| Dance, seed 1 | 0.056 / 0.109 / 0.432 | 0.036 / 0.059 / 0.235 (−35 to −46%) | 0.041 / 0.076 / 0.324 (−25 to −30%) |

| Survival at 3x (95% CI) | `baseline` | `rootpos` | `w1` |
|---|---|---|---|
| Walk, seed 0 | 64.2% [0.60, 0.68] | 79.8% [0.76, 0.83] | 60.8% [0.56, 0.65] |
| Walk, seed 1 | 69.6% [0.65, 0.74] | 75.4% [0.71, 0.79] | 73.5% [0.69, 0.77] |
| Dance, seed 0 | 60.6% [0.56, 0.65] | 55.2% [0.51, 0.60] | 64.8% [0.60, 0.69] |
| Dance, seed 1 | 64.6% [0.60, 0.69] | 56.7% [0.52, 0.61] | 65.0% [0.61, 0.69] |

What the GPU re-run adds:

- **The torso effects repeat across both training seeds.** `rootpos` raises the walk's torso error and lowers the dance's in both seeds, and `w1` lowers both. So the sign flip of `rootpos` between motions is unlikely to be training-seed noise.
- **`w1` helps the dance less than `rootpos` does** (about 25–30% vs 35–49% lower torso error), but unlike `rootpos` it does not hurt the walk.
- **Survival at 3x:** on the walk `rootpos` survives more often than `baseline` in both seeds (clearly in seed 0, with overlapping intervals in seed 1); on the dance it survives less often in both seeds, with overlapping intervals. `w1` is not clearly different from `baseline` on either motion.
- **The GPU survival at 3x is lower than the CPU value for the walk** (64% vs 80% for seed 0), consistent with the GPU averaging over many friction and center-of-mass settings rather than one. The 30-episode CPU survival values should be read as estimates for one physical setting.

Folders in `results/gpu/`: `walk_seed0_warp_n480`, `walk_seed1_warp_n480`, `dance20s_seed0_warp_n480` (and `_rerun`), `dance20s_seed1_warp_n480`. Checksums for the seed-1 and dance `w1` checkpoints are kept with the teammate's training logs.

## Limitations

- **Simulation only.** No real-robot or sim-to-real results.
- **CPU backend for evaluation.** The benchmark ran on the CPU (`cpp`) backend of MuJoCo Playground, which supports one world, while training used the GPU (`warp`) backend. A separate GPU (`warp`) run is reported in [GPU re-run](#gpu-re-run-480-episodes-per-level-two-training-seeds); it is not bit-reproducible and is not mixed with the CPU tables.
- **No randomness without pushes.** At push scale 0 the start is fixed and there is no noise, so the episodes at that level are expected to be identical. We therefore report no confidence interval at 0x: its 30 episodes are one rollout repeated, not 30 samples. Randomness between episodes comes only from the pushes.
- **One fixed friction and center-of-mass draw.** The draw is made once per environment build from a fixed seed. We checked this by building the environment twice in separate runs: the torso error at 0x came out bit-identical (0.08022388815879822 m both times), so all push levels share the same draw and differences between levels come from the pushes. The flip side is that the results describe one friction and center-of-mass setting, not the spread over many settings.
- **Surviving episodes only.** Tracking errors exclude episodes that fell, so errors at 2x and 3x are understated, most for the dance at 3x where 14 of 30 episodes fell.
- **Small samples at high push levels.** At 2x the difference between runs is one or two falls, and the 2x confidence interval still overlaps 1.00.
- **Few training seeds.** The CPU tables use one training seed per motion and variant. The GPU re-run adds a second seed (seed 1) for every motion and variant, and the direction of the torso effects matches; two seeds are still too few to estimate the spread between seeds.
- **Dance clip is 20 s.** A 100 s dance policy was also trained, but a segment near 31 s of the source motion looks like a fall and the policy fails there, so it is not reported here.
- **Defaults, except the reward experiment.** The main results use the default reward. The tuned variants are in the reward experiment above, each with one training seed (`rootpos` changes two parameters together).

## Reproduce

Environment used: Windows 11 with WSL2 Ubuntu 26.04, Python 3.14.4 in the MuJoCo Playground `uv` virtual environment (CPU build: `make sync-cpu`), PyTorch 2.15 (CPU), `rsl-rl-lib` 5.4.2.

```bash
# 1. Prepare a reference motion (30 fps CSV -> 50 fps NPZ), example: first 20 s of the dance
head -n 600 dance1_subject1.csv > dance1_first20s.csv
python -m mujoco_playground.tasks.whole_body.tracking.csv_to_npz \
  --input_csv=dance1_first20s.csv --output_npz=dance1_first20s.npz

# 2. Train (teammate, GPU). This is the command pattern used for the dance clip.
#    The exact command for the walk baseline was not recorded.
uv run --extra rl playground train rsl_rl --env=G1WholeBodyTracking \
  --env_overrides='{"trajectory_path": "dance1_first20s.npz"}' \
  --overrides='{"max_iterations": 3000}' --logdir=<dir>

# 3. Benchmark (this repository)
python eval/benchmark.py \
  --motion=dance1_first20s.npz \
  --checkpoints=baseline=<path/to/model_2999.pt> \
  --push_scales=0,0.5,1,1.5,2,3 --repeats=30 --episode_secs=19 \
  --out_dir=results/dance20s_baseline_n30

# 4. Re-draw the figures from an existing CSV, or print it as a Markdown table
python eval/benchmark.py --replot_from=results/<run>/results.csv
python tools/results_table.py results/<run>/results.csv

# 5. Run the unit tests
python -m pytest eval/test_benchmark_logic.py -v
```

Several checkpoints can be compared in one figure: `--checkpoints=baseline=a.pt,reward=b.pt`.

## Repository layout

```
eval/benchmark.py              rollouts, metrics, CSV and figures
eval/test_benchmark_logic.py   unit tests (fake environment)
tools/results_table.py         results.csv -> Markdown table
tools/gpustatus.sh             read-only snapshot: GPU, running trainings (iter, it/s, ETA), queue jobs
results/<run>/                 results.csv, run_info.json, survival_vs_push.{png,pdf}, tracking_vs_push.{png,pdf}
```

Reference motions, checkpoints and training logs are not in this repository (see below).

## Data, licenses and credits

- **LAFAN1** motion capture data is by Ubisoft and licensed CC BY-NC-ND 4.0. The G1-retargeted version used here is from the Hugging Face dataset `lvhaidong/LAFAN1_Retargeting_Dataset`, which is based on Unitree's retargeting of LAFAN1 using the Interaction Mesh method. We do not redistribute any motion files; the `.csv`, `.npz` and `.pt` files are excluded in `.gitignore`.
- **Unitree G1** robot model, **MuJoCo** and **MuJoCo Playground** (Google DeepMind), **RSL-RL**. See their repositories for their licenses.
- Training logs, configs and checksums supplied by the teammate are kept outside this repository.
- Full list with licenses and what each one means for the submission: [THIRD_PARTY.md](THIRD_PARTY.md).
