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

**Scenarios** (`default.yaml`; `n` = optional, so it prints WARN and never fails the gate):

`nominal` · `push_1x` (training pushes, 5 seeds, ≥ 80 % must survive) · `push_2x` (n) · `latency_1`, `latency_rand_1_2` (1–2 control steps, re-drawn every step at 5 ms resolution) · `latency_2` (n) · `obs_noise` (the training noise ×1) · `gains_low/high` (kp and kd ×0.8 / ×1.2) · `friction_low/high` (×0.5 / ×1.5) · `mass_heavy/light` (×1.1 + 1 kg on the torso / ×0.9) · `clip_targets` (targets clamped to the joint range, plus push ×1) · `official_model` (Unitree's `unitree_mujoco` MJCF with its own meshes, collisions, joint friction and damping, and PD computed in Python into torque motors) · `official_push_1x` (n) · `start_from_default` (n: starts from the default stance, not from reference frame 0) · `combined` (n: everything at once).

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
