# Submission guide: Robot Coding Competition @ Bangkok 2026 (team BEARHUSS)

This file explains what we submit, how to run it, how we checked it, and what we do not know yet.
README.md describes the earlier push-recovery benchmark; this file covers the competition package.
Everything measured here is simulation only (MuJoCo on CPU). No real-robot results exist.

## What is submitted

- One ONNX policy file (weights embedded, single file) plus this source repository.
- The policy maps one observation vector to joint position targets: `q_target = default_pose + action_scale * action`
  at 50 Hz. Per robot profile (`robots/profiles/`):

| Robot | obs | actions | profile |
|---|---|---|---|
| Unitree G1, 23 DoF | 130 | 23 | `g1_23.yaml` |
| Unitree R1, 24 trained joints | 135 | 24 | `r1.yaml` |
| Unitree R1, 26 DoF (24 + head pitch/yaw) | 145 | 26 | `r1_26.yaml` |

- Which robot and which exact observation layout the organizers fix is announced on 15 Dec.
  Until then these profiles are our assumption (see `tools/check_interface.py` and `robots/starter_kit_template.yaml`).
- Deadlines (Asia/Bangkok): round 1 on 16 Dec 12:00, final on 18 Dec 09:00.

## How to run the policy

```bash
pip install numpy onnxruntime pyyaml mujoco        # versions: env_lock/ and cloud/requirements/
python tools/validate_onnx.py --onnx policy.onnx --robot g1_23     # shapes, finite, deterministic, CPU latency
```

`tools/sim2sim/` contains a plain-MuJoCo runner of the ONNX file against the exact training model.
Training (GPU) uses the Docker or native bundle in `cloud/` (`cloud/README.md`); a `requirements` fallback is in `cloud/requirements/`.

## How we check a policy (single safety gate)

```bash
python tools/pre_submit.py --round 1 --robot g1_23 --onnx policy.onnx --motion ref.npz \
    --train_xml <bundle>/g1_23_scene.xml --unitree_mujoco <unitree_mujoco checkout> --workers 4 --out_dir out/
```

`pre_submit.py` runs, in one command: time left to the deadline, ONNX validation, the starter-kit interface check
(when `--spec` is given), the simulation gate (`tools/safety_check.py`, config `tools/safety/default.yaml`),
reference-motion self-collision, source hygiene (clean git, pushed, no secrets, no motion or weight files tracked, archive builds)
and a list of manual items. Exit code 0 means no FAIL.

The simulation gate (`tools/safety/`) covers: pushes 1x and 2x, action latency from 20 to 40 ms and random 1 to 2 steps,
observation noise, PD gain, friction and mass changes, Unitree's official model, a staged start and end (stand, clip, stand),
sampled domain randomization with a sensitivity table, and torso drift (limit 0.5 m).
**All thresholds are our own, not the organizers'.** They will be changed on 15 Dec with `--config` or `--set`.

Related tools in `tools/safety/`:

- `motion_set.py`, `motion_tools.py`: build test motions (re-ordered chain, fast, long, as in manifest.md) from a reference clip.
- `keyframes.py`: write poses in YAML and get `ref.npz` and a pipeline CSV; `blend` joins clips.
- `check_motion.py`: self-collision and joint range of a reference clip.
See `tools/safety/README.md` for options.

## State of the candidates (our gate, 11 Dec 2026, all simulation)

| Policy | push 1x / 2x survival | latency survived | gate verdict | main reason |
|---|---|---|---|---|
| G1-23 dance, smooth r0.25 | 5/5 / 5/5 | at least 40 ms | FAIL | `mass_heavy` ankle roll margin -0.042 rad vs limit -0.04 (borderline, one seed) |
| R1-24 dance, smooth r0.25 | 5/5 / 5/5 | 35 ms, falls at 40 ms | FAIL | `official_stage` torso drift 0.67 m (limit 0.5) |
| R1-26 dance, warm start | 5/5 / 5/5 | falls at 35 ms | FAIL | `official_stage` drift 0.55 m; `stage_dr` drift 1.44 m |

Details: the team folder `hackathon/safety_check/results_merged/update2_1211/` (not in this repository).
A FAIL here is a flag to look at, not proof that the policy fails the organizers' evaluation, whose criteria we do not know yet.

## Known limits and open questions

- Policies were trained with no action delay; behavior beyond 35 to 40 ms of latency is not covered.
- Policies are tied to the reference clip they were trained on; a new clip needs a new training run (`pipeline/new_clip.sh`).
- The 29 to 23 DoF motion conversion either drops columns or uses IK; IK matches the source much better (torso error about 0 deg against 4 to 15 deg).
- Unknown until 15 Dec: robot choice, observation layout, default pose, gains, evaluation latency, MuJoCo version, submission format.
  The checklist of questions is kept by the team (`open-questions.md`).

## Data and licenses

Reference motions come from LAFAN1 (CC BY-NC-ND 4.0). Motion (`.csv`, `.npz`) and weight (`.pt`) files are not in this repository
(see `.gitignore`); the ONNX policy file derived from them is submitted to the organizers only. See `THIRD_PARTY.md`.

## Backup

`bash tools/backup_offmachine.sh [OUT_DIR]` bundles every git branch (including unpushed ones) and the laptop-only checkpoints and clips,
verifies the bundles and writes `SHA256SUMS`. Copy the folder to a USB drive or private cloud storage and check it with `sha256sum -c SHA256SUMS`.
Keep that backup private because of the LAFAN1 license.
