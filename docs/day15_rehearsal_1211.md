# Day-15 rehearsal with a FAKE starter kit (11 Dec, 01:15–02:00 ICT, CPU only)

**Nothing here comes from the organizers.** The kit (`tools/rehearsal/fake_kit/`)
is our guess of what they described: MuJoCo shared eval env, starter kit + I/O
spec, fixed input features, ONE `.onnx`, Unitree G1 23-DoF or R1. It is built to
hit the places where our pipeline can break. Rebuild it with:

```bash
python3 tools/rehearsal/make_fake_kit.py --out ~/rehearsal_1211/kit   # copies Unitree's official MJCFs
```

| Variant | Robot | What is different from us | Our path |
|---|---|---|---|
| V1 `io_spec_v1_g1_23_beyondmimic.json` | G1-23, **Unitree official MJCF, torque PD** | term order, `command` split in 2 terms, Unitree-like default pose, uniform action scale 0.25, obs scales | EXPORT ONLY (after fix 1) |
| V2 `io_spec_v2_r1_history_xyzw_abs.json` | R1 | no state estimation, history 3 frame-major newest-first, xyzw quat, absolute targets, dynamic batch, **opset <= 17** | RETRAIN |
| V3 `io_spec_v3_g1_23_phase_only.json` | G1-23 | proprioception + motion **phase** only, no reference joints | **not possible today** |

## Steps of the runbook, timed

Machine time on NUBNIB, CPU only, while the night queue used the GPU. Commands in `docs/runbook_15_16_dec.md` (corrected copy of `~/Downloads/bearhuss_pitch_1211/03_runbook_15_16_dec.md`).

| # | Step (runbook time) | Time | Result |
|---|---|---|---|
| 0 | GPU / machine check (08:30) | 5 s | `tools/preflight.py` (new): 46 PASS, 1 FAIL = `.venv-tools` has no mujoco |
| 1 | Prince: `safety_check.py --help` with runbook `$TOOLS_PY` (08:30) | – | **BROKE**: `ModuleNotFoundError: mujoco` (`~/src/G1_choreo_balance/.venv-tools`). Works with `~/src/G1_choreo_balance-ready/.venv-tools` |
| 2 | Unzip kit (10:00) | 0.1 s | ok |
| 3 | Write kit YAML from their spec (10:00) | manual | V1 9 terms, V2 7 terms + history; the `ours:` mapping and "history length 3 = 2 past frames" are the human parts |
| 4 | `check_interface.py` (Prince, 10:00) | 0.3 s | **UNCLEAR → fixed**: 7 MISMATCH saying "retrain / update robots yaml" for things the adapter handles, and kp/kd flagged for rounding (99.1 vs 99.098) |
| 5 | `obs_spec.py plan` (10:40) | 0.3 s | **BROKE → fixed**: V1 said RETRAIN only because `command` came as two terms. V2 table printed term blocks for a frame-major kit (offsets did not match the kit docs) |
| 6 | `obs_spec_env_check.py` (10:50) | 4.3 s | OK (V1, V2, kit B) |
| 7a | V1 export only: `export_policy.py --kit_spec` (11:00 path B) | 18 s | parity 0.0 |
| 7b | `onnx_io_adapter.py` | 0.8 s | max rel diff 2.7e-7 |
| 7c | `validate_onnx.py --realtime_s 30` | 31 s | PASS (p99 0.04 ms) |
| 8 | Motion to kit format (`ref_to_kit_motion.py`, new) | 0.4 s | needed: the kit eval wants our reference in its own format |
| 9 | Organizer `check_submission.py` | 0.3 s | PASS |
| 10 | **Organizer `evaluate.py`: our V1 ONNX in Unitree's official G1-23 MJCF, torque PD, their own obs code** | 1 s | **20.0 s of 20.0 s, joint err 0.060 rad, torso err 4.2 cm** |
| 11 | Safety gate on `policy_train_layout.onnx` (12:50) | 16 s | FAIL `obs_noise` action_rate 1.33 > 1.2 rad/step: old policy without smooth DR (the robust queue tonight is the fix). Runbook command itself was wrong (see below) |
| 12 | V2 GPU job 1 as CPU smoke (`KIT_SPEC ... EXPORT=1 DEVICE=cpu`, 2 iters x 16 envs) | 80 s | train 23 s, eval 38 s, export+adapter+validate 15 s. **BROKE → fixed**: kit wants opset 17, we export 18 |
| 13 | V2 check_submission + evaluate | 2 s | PASS (dynamic batch, batch 4 ok); falls at 0.8 s = untrained 2-iter net (plumbing only) |
| 14 | Job 2 warm start as written in the runbook (13:00) | 10 s | **BROKE → fixed**: no `KIT_SPEC` → crash on 381 vs 135 width. Same-width layouts would load SILENTLY: now refused by `obs_spec.py warmcheck` |
| 15 | V3 plan | 0.3 s | **GAP**: `motion_phase` is no term of ours. Needs a Playground term + scratch retrain (est. 1–2 h dev + 50 min GPU). Q&A #2 asks it: get that answer first |

V1 end to end (kit file written → checked submission → organizer score) = about **1 min of machine time** plus 30 s of validate. No GPU.

## Sensitivity of the V1 result (fake organizer eval, 20 s dance1, G1-23)

| Condition | Survival | Joint err (rad) | Torso err (m) |
|---|---|---|---|
| spec as written | 1.00 | 0.060 | 0.042 |
| Unitree legged_gym leg gains (100/150/40) instead of ours | 1.00 | 0.070 | 0.056 |
| 1 step (20 ms) action latency | 1.00 | 0.064 | 0.054 |
| 2 steps (40 ms) latency | 1.00 | 0.085 | 0.099 |
| obs noise std 0.05 | 1.00 | 0.072 | 0.049 |
| sim_dt 0.002 | 1.00 | 0.060 | 0.040 |
| policy at 40 Hz / 60 Hz | 1.00 / 1.00 | 0.066 / 0.062 | 0.056 / 0.073 |
| negative control: obs noise std 1.0 | 0.04 | 0.47 | 0.15 |
| **negative control: `policy_train_layout.onnx` submitted instead of the kit file** | **0.10** | 0.35 | 0.69 |

The last row is the dangerous one: the train-layout file has the SAME tensor
names and shape, so `check_submission.py` and `validate_onnx.py` both PASS it,
and it falls at 2 s. Only the deliverable `export/<kit file_name>` may go to
`~/submit/`, and the organizer eval (if they give one) must run on the exact
uploaded file.

Note: the 40 ms latency case survives here but falls in `safety_check`
(latency_2). The fake eval holds the pose during the first delayed steps;
safety_check's latency model is harsher. Trust the harsher one.

## Fixed in this branch

1. `robots/obs_spec.py`: `ref_joint_pos` + `ref_joint_vel` = our `command` when that makes the kit a default layout → EXPORT ONLY. Retrain-path layouts are unchanged (kit B/C checkpoints trained tonight stay valid; tested).
2. `robots/obs_spec.py plan`: frame-major kits print real frame offsets.
3. `robots/obs_spec.py warmcheck` + `new_clip.sh`: warm start refused across input layouts.
4. `tools/onnx_io_adapter.py`: down-converts to the kit's `onnx.opset`; equivalence check also at batch 4 for dynamic-batch kits.
5. `tools/check_interface.py`: adapter-handled differences are `ADAPTER`, not `MISMATCH`, when the kit compiles; gains compared with 1 % relative tolerance.
6. `pipeline/new_clip.sh DEVICE=cpu`: hides the GPU (CUDA_VISIBLE_DEVICES=, JAX cpu, mesa EGL). Before, every CPU smoke opened a CUDA context and slowed the night queue 0.87 → 1.12 s/iter. Verified: 0 GPU processes during a full CPU run.
7. Corrected runbook: `docs/runbook_15_16_dec.md`.

## Not fixed (needs Ness)

- `~/src/G1_choreo_balance/.venv-tools` and the `bearhuss:cu13` image's `.venv-tools` lack `mujoco==4.1.0` (in `tools/requirements-tools.txt` since PR #6): safety check cannot run there, also not on AWS from the bundle. Fix = `uv pip install --python <venv>/bin/python mujoco==4.1.0` + rebuild bundle. Not done: no installs without your OK.
- V3 phase input: design decision after the Q&A answer.
- `joint_pos` alias maps to `joint_pos_rel`. If a kit means absolute `joint_pos`, that is silently wrong: always write `ours:` explicitly in the kit file.
- Guessed but untested: organizer start state (we start on frame 0 with joint velocities), fall rule, IMU site (Unitree `imu` at pelvis origin vs our `imu_in_pelvis` 4.5 cm off; the V1 result says it does not matter much).
