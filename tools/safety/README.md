# Safety gate for `policy.onnx` (CPU MuJoCo, PASS/FAIL)

The organizers put a policy on the real robot only if it passes their safety
check, and they announce the criteria on 15 Dec. This tool runs our own check
first, in plain MuJoCo on CPU. That means no Playground, no GPU, and it works
on Windows.

```bash
.venv-tools/bin/python tools/safety_check.py --robot g1_23 \
    --onnx runs/<run>/export/policy.onnx --motion runs/<run>/ref.npz \
    --train_xml runs/mjcf/g1_23_mjcf/g1_23_scene.xml \
    --unitree_mujoco ~/src/unitree_assets/unitree_mujoco \
    --out_dir runs/<run>/safety
```

Windows (PowerShell): `.venv-tools\Scripts\python tools\safety_check.py ...`, using the same flags.
Setup on any OS: `pip install mujoco onnxruntime onnx numpy pyyaml pytest`.

The exit code is 0 for PASS, 1 for FAIL and 2 for bad input. The run writes `report.md` (a table per scenario) and `report.json` (every metric plus the config it used).

## Inputs

| Flag | What |
|---|---|
| `--robot g1_23\|r1\|r1_26` or `--profile X.yaml` | Robot profile (`robots/profiles/`): joint order, default pose, limits, kp/kd, effort, action scale, obs layout |
| `--train_xml` | The exact training MJCF (`tools/sim2sim/export_mjcf.py`; the bundles `g1_23_mjcf/`, `r1_mjcf/`) |
| `--motion` | The `ref.npz` the policy tracks. Any length works, so test full-song clips too |
| `--unitree_mujoco DIR` / `--official_xml` | Unitree's official model for the `official_*` scenarios |
| `--scenarios a,b` `--quick` `--seconds N` | Run a subset, use 1 seed each, or cut the clip |
| `--config my.yaml` `--set k.path=value` | Override thresholds or scenarios (see below) |
| `--plugins my_checks.py` | Extra checks (see "Extending") |
| `--workers N` `--seeds N` | Run a scenario's seeds in N processes (Linux/macOS; ignored on Windows) / override every scenario's seed count |

## What it checks

**Static (the ONNX file):** the file is single and self-contained, outputs stay finite on inputs ×0/1/10/100, and the output is deterministic.

**Per scenario, on every rollout until the clip ends or the robot falls:**

| Check | Default limit |
|---|---|
| NaN/Inf in obs, action or sim state | 0 |
| Survival rate over the seeds (fall = the training terminations: torso z ±0.25 m, torso gravity-z ±0.8, feet/hands z ±0.25 m, pelvis < 0.25 m) | per scenario (`min_survival`) |
| Hard joint-limit margin (negative = pressed into the stop) | ≥ −0.04 rad |
| Time outside the soft range (90 %) | ≤ 10 % |
| PD torque before clipping ≥ 98 % of the effort limit (worst joint) | ≤ 5 % of time |
| Joint speed | ≤ 30 rad/s |
| Action rate / RMS / jerk, on the PD target (`action_scale·a`) | ≤ 1.2 / 0.15 / 1.5 rad per step |
| Pelvis tilt / pelvis height | ≤ 60° / ≥ 0.40 m |
| Self-collision / non-foot ground contact | ≤ 2 % / 0 % of time |
| PD target past the joint range, torque peak, torso tracking error, raw \|a\| | INFO only |
| Pelvis xy drift from the reference (max / at the end), distance travelled from the start vs the stage radius | INFO until we know the stage size |

**Scenarios** (`default.yaml`; `n` = optional, so it prints WARN and never fails the gate):

`nominal` · `push_1x` (training pushes, 5 seeds, ≥ 80 % must survive) · `push_2x` (n) · `latency_1`, `latency_rand_1_2` (1–2 control steps, re-drawn every step at 5 ms resolution) · `latency_2` (n) · `obs_noise` (the training noise ×1) · `gains_low/high` (kp and kd ×0.8 / ×1.2) · `friction_low/high` (×0.5 / ×1.5) · `mass_heavy/light` (×1.1 + 1 kg on the torso / ×0.9) · `clip_targets` (targets clamped to the joint range, plus push ×1) · `official_model` (Unitree's `unitree_mujoco` MJCF with its own meshes, collisions, joint friction and damping, and PD computed in Python into torque motors) · `official_push_1x` (n) · `start_from_default` (n: starts from the default stance, not from reference frame 0) · `combined` (n: everything at once).

**Stage show** (`stage_*`): the clip is wrapped as it would run on stage. The robot stands in the default pose for 1 s, blends into the first frame over 2 s, dances, blends back to the default stance over 2 s, and has to hold it for 5 s (`tools/safety/stage.py`, the blends are FK of the training model, so the reference never teleports). Falls are labelled with the phase (`hold_in / ramp_in / clip / ramp_out / hold`). `stage_nominal` is required. `stage_dr` and `stage_dr_push_1x` (n, 40 seeds) draw per seed: friction ×0.5–1.25, torso payload −1…+3 kg, kp and kd ×0.85–1.15 per joint, one fixed action latency of 0–20 ms, plus the training obs noise. These ranges are our guesses for the venue until the organizers say more.

**Which factor makes it fall:** any of `friction_scale, mass_scale, torso_payload_kg, push_scale, obs_noise_scale, kp_scale, kd_scale` can be `[lo, hi]` instead of a number (drawn per seed), and `latency_steps_episode: [lo, hi]` draws one fixed delay per seed. The report then adds "Where and why it falls": falls per third of each range, strongest factor first, e.g. `friction_scale 0.5-0.75: 9/14 | 0.75-1: 2/13 | 1-1.25: 1/13`. It is a one-factor view of a joint random draw; confirm the factor with a scenario that varies only it.

**Reference motion check** (no policy): `tools/safety/check_motion.py --robot g1_23 --train_xml ... --motion ref.npz` poses every frame and lists self-penetrations deeper than 5 mm and joint angles past the range. Run it on every new clip (keyframe, blend, retarget) before training.

## Changing the criteria on 15 Dec (no code)

```yaml
# kit_safety.yaml -> --config kit_safety.yaml
thresholds:
  joint_vel_max_rad_s: 20
  target_beyond_limit_frac_max: 0.0     # if they forbid targets outside the range
scenarios:
  latency_2: {required: true}
  push_2x: {required: true, min_survival: 0.8}
  my_test: {seeds: 3, push_scale: 1.5, kp_scale: 0.9}
```

You can also pass one-offs: `--set thresholds.tilt_max_deg=45 --set scenarios.combined=null`.
For a new observation layout, register its term in `sim.OBS_TERMS` and list it in the profile.

## Extending (shared with Prince's self-check)

`checks.py` has no simulator dependency. A check is one function:

```python
# prince_checks.py  ->  --plugins prince_checks.py
from tools.safety.checks import check, Result

@check("ankle_torque_peak")
def ankle_torque_peak(logs, thr, prof, scenario=None):
  # logs: one RolloutLog per seed (q, qd, tau, action, target, contacts, ...)
  ids = [i for i, j in enumerate(prof["joints"]) if "ankle" in j]
  peak = max(abs(l.arrays()["tau"][:, ids]).max() for l in logs)
  return [Result.gate("ankle_torque_peak", peak, thr.get("ankle_tau_max"), "<=", "Nm")]
```

The tests (`python -m pytest tools/safety -v`) also prove that the gate fails a zero-action policy (falls in 0.14 s), a NaN policy and the real policy with its actions ×3.

## Results on 2026-12-10 (NUBNIB, CPU only)

| Policy | Clip | Verdict | Time | Notes |
|---|---|---|---|---|
| G1-23 dance1 (`ready/runs/dance1_first20s_1210_1739`) | 20 s | **PASS** | 25 s | Official model OK (torso error 4.0 cm). It survives push ×2 5/5. It falls with 2 steps (40 ms) of latency, and survives only 1 of 3 runs in `combined` |
| R1 dance1 (`monitor/runs/dance1_first20s_1210_1932`) | 20 s | **PASS** | 23 s | Official R1 meshes OK (8.3 cm). It falls with 40 ms latency (0.9 s) |
| G1-23 walk1 (`ready/runs/walk1_subject1_1210_1829`) | 261 s | **FAIL** | 3.7 min | Over the long clip it falls with random latency 1–2 (0/3), friction ×0.5 and `clip_targets` (2/3). The ankle presses into its stops and action rate reaches 2.1 rad/step under push ×1 |

What this means for training: the 20 s dance policies are safe as they are. **Latency** is the weak spot on both robots, and the walk policy (the long clip) is not robust. Action delay / latency randomization in training (the robustness thread) should fix both. Then re-run this gate.

Not tested: a real Windows run (the code is plain Python with `os.path`, no fork/signals), `r1_26` (no 26-joint training MJCF bundle on this machine; the `official_*` scenarios SKIP there because Unitree's R1 file has no head joints), the real robot.

## Results on 2026-12-11 with the stage show (CPU only, `--workers 4`)

Same four policies as the bundles we have (`g1_23_mjcf/`, `r1_mjcf/`, `r1_26_mjcf/`, the 1210 walk zip). No `--unitree_mujoco` on this machine, so the `official_*` rows SKIP. Times are wall clock for all scenarios.

| Policy | Verdict | `stage_dr` survival | `stage_dr_push_1x` survival | New findings |
|---|---|---|---|---|
| G1-23 dance1 20 s | **PASS** | 39/40 | 37/40 | Holds the stance at the end in all but 1–2 seeds (falls in `hold`). Strongest factor under push: latency 13–20 ms (3/19 fell, 0/21 below) |
| R1 dance1 20 s | **FAIL** | 39/40 | 36/40 | `stage_nominal` fails: started from the default stance, the policy leans ~5° and walks off (0.7 m during the 3 s lead-in, 1.66 m off the reference 1 s into the dance), with the right ankle pitch 0.24 rad into its stop at the switch to the clip |
| R1_26 dance1 20 s | **FAIL** | 39/40 | 32/40 | Same walk-off, smaller: 0.64 m drift in `stage_nominal` (gate 0.5 m) |
| G1-23 walk1 261 s | **FAIL** | 28/40 | 18/40 | Falls cluster at 86–113 s of the clip; latency 13–20 ms → 10/19 fell vs 2/21 below 13 ms |

What to do: R1 has never seen the default stance in training (the clip starts mid-pose), so pad the training clip with 1–2 s of default standing blended into the first frame and out of the last one, or randomize the start pose, then re-run `stage_nominal`. For all robots, put action latency 0–20 ms in training randomization (it is the top factor for the G1 dance and the walk).

**Training on a staged clip** (the fix for R1's walk-off): `python tools/safety/stage.py --robot r1 --train_xml r1_scene.xml --motion ref.npz --out ref_staged.npz` writes the stand → blend → clip → blend → stand clip as a ref.npz with the same keys and widths (plus `phase`), velocities included. On the R1 dance1 clip it adds no self-collision frames (`check_motion.py`: 98 before and after); the feet slide 5–9 cm during the 2 s blends while the stance width changes.

## Official Unitree model (2026-12-11, `unitree_mujoco` @ 1eb6642)

`git clone --depth 1 https://github.com/unitreerobotics/unitree_mujoco` then pass `--unitree_mujoco <dir>`.

| Policy | `official_model` | `official_push_1x` (10 seeds) | `official_stage` | `official_stage_dr` (20) | torso err, train → official |
|---|---|---|---|---|---|
| G1-23 dance1 | PASS | 10/10 | PASS | 20/20 | 3.8 → 4.0 cm |
| R1 dance1 | PASS | 10/10 | **FAIL** (drift 0.66 m) | 19/20, drift up to 1.18 m | 4.7 → 8.3 cm |
| R1_26 dance1 | PASS | 10/10 | **FAIL** (drift 0.71 m) | 19/20, drift up to 1.38 m | 4.4 → 6.7 cm |
| G1-23 walk1 | PASS | 9/10 (fall at 88 s) | not run | not run | 7.2 → 8.1 cm |

For `r1_26`, Unitree's R1 file welds the head (meshes on `torso_link`, mass lumped in), so `sim._add_missing_joints` rebuilds `head_pitch_link`/`head_yaw_link` with the training model's hinge, mass and inertia, moves the head meshes onto them, takes their mass off the torso (total mass unchanged, 28.94 kg) and adds torque motors. The official model changes little for G1-23. R1 tracks about twice as badly on it, and the stand-start walk-off seen on the training model shows up there too, so it is the policy, not our training MJCF.

## Latency margin (2026-12-11)

`latency_1_5` (30 ms) and `latency_1_75` (35 ms) join `latency_1` (20 ms) and `latency_2` (40 ms) so the margin can be read off. G1-23 dance and R1 dance survive every seed up to 35 ms and fall at 40 ms (R1 at 0.9 s with a ~4 Hz ankle oscillation, action-rate rms ×4; G1 at the single-leg lift at 13.9 s, where joint speed reaches 18 rad/s against 10 at 35 ms). The G1-23 walk survives up to 20 ms only. `tools/pre_submit.py` prints this as "latency margin" and warns below 40 ms. Fix: randomize action delay 0 to 2 control steps (and observation delay 0 to 1) in training.

## Before every upload: `tools/pre_submit.py`

One command that runs `validate_onnx.py`, `check_interface.py` (with `--spec`), this safety gate, `check_motion.py` and source checks (git clean and pushed, no credentials, no motion/weight files or files over 25 MB tracked in the public repo, README and requirements present, `git archive` zip builds), prints the SHA-256 of the ONNX and the time left to the round's deadline, and lists what only people can check. Nothing is uploaded, tagged or pushed. Exit 0 = no FAIL. See the module docstring for the command line; `--skip_sim` runs everything except the simulation in about 5 s.

## Test motion set (motion_tools.py, motion_set.py)

`motion_tools.py` edits reference clips (ref.npz, 50 fps) without retraining: `slice_clip`, `chain`
(yaw/xy alignment plus smoothstep/slerp blend), `repeat`, `time_scale`, and `lint_clip`
(FK match, joint range, speeds, tilt, pelvis height, foot below floor, step jumps, self-collision).
Body poses are recomputed by FK of the training MJCF, so the file format equals the source.

```
python tools/safety/motion_set.py --robot g1_23 --bundle <bundle dir> --out <dir>
```

builds four categories: `chain_remix`, `fast_switch` + `fast_x1_5`, `long_dance_x5` (+ `long_walk` for G1),
and `push` (scenarios only). It writes `manifest.md` with lint metrics and the gate command per clip.
For `r1_26` use the 24-joint `r1` clips (the gate pads the head joints).
A policy trained only on one dance may exceed drift or joint-limit thresholds on remix/long clips:
that shows what to add to training, it is not a tool fault.

Do not commit generated clips: they are LAFAN1-derived (CC BY-NC-ND, team use only) and the repo is public.

## Keyframes -> clip (keyframes.py)

Write poses by joint name in YAML (see the module docstring), then

```
python tools/safety/keyframes.py build poses.yaml --robot-profile robots/profiles/g1_23.yaml \
    --train-xml <bundle>/g1_23_scene.xml --n-bodies 30 --out out_dir
python tools/safety/keyframes.py blend a.npz b.npz --blend-s 1.5 ... --out out/x.npz
```

`build` writes `ref.npz` (50 fps, same format as the training references), `ref.csv` (30 fps pipeline layout,
g1_23 only), and `report.json` (lint of both). Unspecified joints hold their previous value; unknown joint names and
values outside the hard limits are errors; pelvis height is automatic (feet stay on the floor).
Measured with the dance policy: standing and a 0.3 rad arm raise are survived; arm swings of 1.0 rad or more within
1.5 s make a dance-only policy fall (0.8 to 1.0 s). A new clip needs its own training run (pipeline/new_clip.sh).

## One tool, two threshold profiles (Prince's self-check merged, 11 Dec)

Prince's `safety_check.py` (README of 10 Dec) and this gate are now one tool.
The rollouts are the same code; only the criteria differ.

| Flag | Scenarios | Thresholds |
|---|---|---|
| `--threshold_profile ness` (default) | `default.yaml` (18 scenarios) | as above; nothing changed |
| `--threshold_profile prince` | push sweep: one scenario per `--push_scales` (default 0,1,2) × `--episodes` (default 10) | `profiles/prince.yaml`: target jump ≤ 0.5 rad/step, limit overshoot ≤ 0.02 rad (≤ 0.01 with no push = FAIL), startup jump ≤ 0.5, joint speed ≤ 20 rad/s placeholder, torque sat ≤ 5 % (FAIL); survival 100 % at ≤ 1×, ≥ 90 % above. Jump/overshoot/speed are **WARN** levels → verdict "PASS with warnings" |
| `--threshold_profile both` | both, one after the other | exit 1 if either profile FAILs |

Prince's own command line still works (`--xml` = `--train_xml`; `--push_scales`/`--episodes` imply the prince profile):

```bash
python tools/safety_check.py --xml g1_23_mjcf/g1_23_scene.xml --profile g1_23_mjcf/g1_23.yaml \
  --onnx g1_23_mjcf/policy.onnx --motion g1_23_mjcf/ref.npz --push_scales 0,1,2 --episodes 30 --out_dir results/
```

Extra outputs in `--out_dir`: `report_prince.md/.json`, `summary.json` (verdict, "PASS with warnings", worst metric per scenario, per profile) and `episodes.csv` (one row per rollout, every metric, as in his script).
New check `startup_jump_max`: the largest target jump in the first 0.1 s, **including** the jump from the start pose to the first target. It is INFO in the ness profile.
Two intentional differences from his script, both stricter: a fall uses the full training terminations, and torque saturation is the worst joint's fraction of time.

## Opt-in robustness scenarios: state estimator and control timing

`--config tools/safety/extra_estimator.yaml` and `--config tools/safety/extra_timing.yaml` add optional scenarios. They only WARN and never change the gate. Use `--scenarios` to run just them. The keys are documented in each file:

- **Estimator / obs noise:** for each obs term, `obs_bias`, `obs_drift` (random walk), `obs_scale_err`, `obs_delay_steps`, `obs_noise_terms` + `obs_noise_dist: gaussian`. Example: `base_lin_vel` from leg odometry, or `motion_anchor_pos_b` with a mocap or odometry position error.
- **Timing:** `control_hz` (policy rate; the reference keeps real time), `ctrl_jitter_ms`, `ctrl_drop_prob` (missed tick, old target held), and `sim_dt_s` (1 ms physics so sub-5 ms jitter and 60 Hz are exact).

Measured 11 Dec (CPU, dance1 20 s; numbers in `RESULTS_1211.md`): both G1-23 and R1 survive every scenario in both files. Their breaking points are a **0.8 m/s** constant `base_lin_vel` bias and **60 %** dropped ticks. Anchor-position bias up to 0.4 m, 25–80 Hz control, 10 ms jitter and 40 % drops still survive, with a higher torso error.
These results come from simulation only: no motor or bus dynamics are modelled, so they are an optimistic bound.
