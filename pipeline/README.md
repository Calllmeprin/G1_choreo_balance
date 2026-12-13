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

## Robustness, routines and the auto report (opt-in, 11 Dec)

Nothing below changes a default: a plain `new_clip.sh clip.csv 500` behaves as before.

```bash
# Sim-to-real DR on top of the task's own (COM, foot friction, pushes, obs noise):
# action latency 0-40 ms (0-2 control steps), kp/kd x0.8-1.2, link mass x0.9-1.1 +
# torso -1..+3 kg, foot friction 0.2-1.25 + joint friction 0-0.2 Nm, obs noise x1.5.
# Ranges chosen to cover tools/safety_check.py's scenarios. Same obs/action
# layout -> warm start works.
DR=robust,cliptargets ...    # + clamp PD targets to the joint range (deploy must clamp too)
DR=robust pipeline/new_clip.sh clip.csv 1000 warm.pt
DR=delay,gains pipeline/new_clip.sh ...        # only some parts (pipeline/dr.py)

# Full-song eval (no 20 s cap) and a nominal run also evaluated under DR (A/B):
EVAL_MAX_S=0 EVAL_DR=robust pipeline/new_clip.sh song.csv 1000 warm.pt

# Routine = several clips, stance at both ends, seams scored (tools/routine/README.md)
python tools/routine/chain_clips.py routine.yaml --out ~/clips/routine1.csv
DR=robust EVAL_MAX_S=0 pipeline/new_clip.sh ~/clips/routine1.csv 1000 warm.pt
```

| file | what |
|---|---|
| `pipeline/dr.py` | DR components and ranges, applied to the env config in memory (no Playground edit) |
| `pipeline/train_hooks.py` | launches Playground `train.py` with DR / `PUSH_MULT` patched in; used only when one is set |
| `eval/benchmark.py --dr=... --seams=...` | eval under DR; per-step body error + action rate around seams |
| `eval/seams.py` | seam metrics (numpy only) and `shift` of a sidecar onto the run's slice/speed |
| `tools/routine/chain_clips.py` | stance -> clip -> min-jerk blend -> clip -> stance, writes `.seams.json` |
| `pipeline/run_report.py` | end of every run: `runs/<run>/report.md`, a row in `runs/timing_log.csv` (new columns appended at the end, an old header is upgraded in place) and in `runs/report_log.md` |

Every run also keeps `dr.json` (exactly what was randomized) and, for routines, `seams.json`.

## Not verified yet (run these first, before trusting it on the day)

This was written without a working simulator (the stack could not be installed where it was written). The pure-numpy parts are unit-tested; the rest is checked against the source of the pinned commit, not run.

1. `pipeline/new_clip.sh walk1_subject1.csv 50` end to end: does each stage start?
2. `prep_motion.py --lint_only` on the full `dance1_subject1.csv`: it will **not** flag the ~31 s segment, and that is correct. Measured on that clip: pelvis tilt peaks at 36° (21 s) in frames 0–800 and 43° (31.5 s) in frames 880–980, pelvis height and joint speed are the same (z_min 0.61 m, ≤ 12.8 rad/s). A 43° bow is a normal dance pose, so no threshold between 36° and 43° would be robust. The lint catches data glitches only; it cannot predict which segments are hard to track. `lint.json` now has `worst_at_s` (when each peak happens) so you can compare the peaks with where training episodes actually fail.
3. `render_rollout.py` on the existing walk `w1` checkpoint: robot and reference should move in sync.
4. `export_policy.py` on the same checkpoint: obs width 160, parity < 1e-4.

## Switching robots (prep for the 15 Dec announcement)

Robot facts (joints, default pose, gains, action scale, obs layout, CSV width, control rate, env id, ONNX I/O) live in `robots/<name>.yaml`; every script reads them. Default `g1_29`; choose another with `ROBOT=<name>` or `--robot`.

For `ROBOT=g1_23` / `r1`, a 36-column G1-29 clip is mapped by joint name by default (`RETARGET=drop`: waist roll/pitch and wrist pitch/yaw are simply lost, the torso ends up 10-30 deg off on dance clips). `RETARGET=ik` first runs `tools/retarget/robot_ik.py` (whole-body IK on the target robot, CPU, seconds) so the torso, feet and hands match the source. See `tools/retarget/README.md`.

```bash
# 15 Dec: fill robots/starter_kit_template.yaml from the starter kit, then
.venv-tools/bin/python tools/check_interface.py --spec robots/starter_kit_15dec.yaml [--no_se]
.venv-tools/bin/python tools/validate_onnx.py --onnx runs/<run>/export/policy.onnx --spec robots/starter_kit_15dec.yaml --realtime_s 30
# tests (Playground venv runs the Playground cross-checks, .venv-tools the ONNX ones)
~/mujoco_playground/.venv/bin/python -m pytest robots/ tools/ pipeline/test_pipeline_logic.py eval/test_benchmark_logic.py
```

### Organizer-fixed observations (`KIT_SPEC`)

Write the kit's input spec into one YAML (`robots/kits/`, format in `robots/starter_kit_template.yaml`). Then `robots/obs_spec.py plan` says export-only or retrain, `KIT_SPEC=<yaml> EXPORT=1 pipeline/new_clip.sh ...` trains in that layout (needs Playground branch `ness-obsspec`) and writes the kit's single-file ONNX, already validated. Day-of steps and measured times: `docs/day15_obs_runbook.md`; how it works: `robots/kits/README.md`.

See `docs/robot_switch/` for the audit (what is still hard-coded in the Playground), GMR support for G1 23-DoF / R1, and the from-scratch time plan. `.venv-tools` setup: `tools/requirements-tools.txt`.
