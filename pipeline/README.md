# Competition pipeline: new clip → policy → eval → video

Built for the event (15–18 Dec 2026), where the task is unknown in advance. The bet: the team that can turn a **new** reference clip into a policy, a number and a video fastest has the most iterations left to improve.

```
clip.csv ──prep_motion.py──► ref.npz ──train (warm start optional)──► model_N.pt
   (trim / slow down / lint)                                            │
                                   ┌────────────────────────────────────┤
                                   ▼                                    ▼
                      eval/benchmark.py (quick, n small)     render_rollout.py → demo.mp4
                                   │                                    │
                                   └──────► runs/timing_log.csv ◄───────┘
                                                     export_policy.py → policy.pt/.onnx + deploy_spec.json
```

## Facts read from MuJoCo Playground `e8fd2fb` (not guessed)

Source: `mujoco_playground/tasks/whole_body/tracking/task.py`, `robots/g1/sim/device.py`, `_src/rl/rsl_rl/env_rl_config.py`, `rl/rsl_rl/train.py`.

| Item | Value |
|---|---|
| Control rate | **50 Hz** (`_CONTROL_TIMESTEP = 0.02`), physics 200 Hz (0.005 s, decimation 4) |
| Action | **29** joint position offsets: `q_target = KNEES_BENT_JOINT_POS + ACTION_SCALE * a` |
| Action scale | `0.25 * effort_limit / kp` per joint: 0.439 (5020 joints), 0.548 (hip pitch/yaw, waist yaw), 0.351 (hip roll, knee), 0.075 (wrist pitch/yaw) |
| PD gains | kp = armature·(2π·10 Hz)², kd = 2·2.0·armature·ω → kp ≈ 14.3 / 28.5 / 40.2 / 99.1 / 16.8, kd ≈ 0.91 / 1.81 / 2.56 / 6.31 / 1.07 (5020 / 2×5020 waist-pitch-roll+ankles / 7520-14 / 7520-22 / 4010) |
| Actor obs | **160** = ref joint pos+vel (58) + ref torso pos in robot frame (3) + ref torso rot 6D (6) + base lin vel (3) + base ang vel (3) + joint pos rel (29) + joint vel (29) + last action (29) |
| Actor obs, `has_state_estimation=False` | **154** (drops ref torso pos and base lin vel — the two a real G1 cannot measure without an estimator) |
| Critic obs | 286 (adds 14 body positions + 14 body 6D orientations, no noise) |
| Steps per iteration | 4096 envs × 24 = 98,304 (3000 it ≈ 294.9 M steps) |
| Checkpoint interval | `save_interval = 500` by default → a 300-iteration run saves **nothing** but the final model; the pipeline sets 100 |
| Warm start | `train.py --resume_path` loads actor + optimizer + iteration counter, **re-initialises the critic** |
| Reward weights | not exposed via `--env_overrides`; variants live on git branches (`ness-w1`, `ness-tuned`) |

## Usage

```bash
# Training machine (GPU). Checkout must be on the reward branch you mean to use.
git -C ~/mujoco_playground switch ness-w1
pipeline/new_clip.sh ~/clips/dance2_subject3.csv 500                       # scratch
pipeline/new_clip.sh ~/clips/dance2_subject3.csv 500 logs/dance_w1/model_2999.pt   # warm start

# Slice and slow down a clip; stop if the lint flags something
START_S=5 END_S=25 SPEED=0.9 pipeline/new_clip.sh clip.csv 500

# Real-robot-friendly observations + deploy export (scratch only, see below)
NO_SE=1 EXPORT=1 pipeline/new_clip.sh clip.csv 1000
```

**`NO_SE=1` cannot warm-start.** It builds a 154-wide actor input and every existing checkpoint is 160 wide, so `--resume_path` would fail on a shape mismatch; the script refuses the combination. Train one `NO_SE=1` checkpoint from scratch first (e.g. dance, 3000 iterations) and warm-start later NO_SE runs from that.

A missing checkpoint path also stops the script: `train.py` would otherwise silently train from scratch.

Every run lands in `runs/<clip>_<MMDD_HHMM>/` (`lint.json`, `ref.npz`, `train/`, `eval/`, `demo.mp4`, `pipeline.log`) and appends one row to `runs/timing_log.csv` (with a `host` column: timings from different machines are not comparable).

**Evaluator (CPU, Windows/WSL):** the lint and the summariser need only numpy:

```bash
python pipeline/prep_motion.py --input_csv=clip.csv --out_dir=/tmp/x --lint_only
python -m pytest pipeline/test_pipeline_logic.py -v
```

## Not verified yet (run these first, before trusting it on the day)

This was written without a working simulator (the stack could not be installed where it was written). The pure-numpy parts are unit-tested; the rest is checked against the source of the pinned commit, not run.

1. `pipeline/new_clip.sh walk1_subject1.csv 50` end to end: does each stage start?
2. `prep_motion.py --lint_only` on the full `dance1_subject1.csv`: it will **not** flag the ~31 s segment, and that is correct. Measured on that clip: pelvis tilt peaks at 36° (21 s) in frames 0–800 and 43° (31.5 s) in frames 880–980, pelvis height and joint speed are the same (z_min 0.61 m, ≤ 12.8 rad/s). A 43° bow is a normal dance pose, so no threshold between 36° and 43° would be robust. The lint catches data glitches only; it cannot predict which segments are hard to track. `lint.json` now has `worst_at_s` (when each peak happens) so you can compare the peaks with where training episodes actually fail.
3. `render_rollout.py` on the existing walk `w1` checkpoint: robot and reference should move in sync.
4. `export_policy.py` on the same checkpoint: obs width 160, parity < 1e-4.
