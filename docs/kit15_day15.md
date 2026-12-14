# 15 Dec first hour: reference JSON, interface.json, mock runner

Tools added 14 Dec in `tools/kit15/` (tests: `python -m pytest tools/kit15/test_kit15.py -q`, 17 pass).
Everything here was written BEFORE seeing any organizer file. Verified = tested on our own
synthetic data. Assumed = a guess about the real files. Full flow after step 4:
`docs/day15_obs_runbook.md`.

## What the 14 Dec briefing gave us (the only facts)

| Fact | Status |
|---|---|
| Rehearsal interface 80 inputs, 23 raw actions, opset 18 | from slides, official `interface.json` on 15 Dec |
| One reference clip per round, JSON (`reference-R1.json`, `reference-R2.json`) | from slides |
| 600 frames at 30 fps | **unconfirmed** |
| Kit: `runner.py`, `practice.json`, `given.py`, `interface.json`, `submission.json` | from slides |
| ONNX is checked AFTER the receipt, broken file = a wasted attempt | from slides |

Everything else (JSON key names, units, quaternion order, what the 80 inputs are) is a guess.

## The big risk: what are the 80 inputs?

Our policy reads the reference motion (46 numbers for joint pos+vel) in its input. If the 80 inputs
do not contain the reference, the retrained policy cannot be a tracker with a reference input; it
must know where it is in the dance from a clock/phase term, or it must memorise the dance.
`interface_to_kit.py` flags every kit term we cannot compute and says why. Typical shapes of 80
with 23 joints (GUESS): 3 ang vel + 3 gravity + 23 joint pos + 23 joint vel + 23 last action = 75,
plus 5 unknown. Cases:

| What the 5 turn out to be | What to do |
|---|---|
| terms we have (e.g. `base_quat` 4 + 1) | plan says RETRAIN, flow works as in the rehearsal |
| a phase / time / progress term | NEW env term in Playground (`_spec_term_factories` + `TERMS`), scratch retrain (est. 1-2 h dev + 50 min GPU, `docs/day15_rehearsal_1211.md` row V3). Ask how phase is defined (t/T of the clip? looped?) before coding |
| a velocity command | `ours: ignore` only if the organizers feed a constant |
| reference joints (some future window) | map to `ref_joint_pos` / `command`; check how many future frames |

Ask the organizers on 15 Dec if it is not in the files: **how does the policy know the reference?**

## Tools

| Tool | Does | Verified on synthetic data |
|---|---|---|
| `ref_json_to_csv.py` | reference JSON -> `prep_motion.py` CSV (root xyz, quat xyzw, joints in our order). Guesses layout (frame dicts, columns, flat rows, joint objects, packed root), joint names (normalised, any order, 29-DoF without names), deg/rad, mm/cm/m, wxyz/xyzw, Y-up/Z-up, fps (key, dt, timestamps in s or ms, else 30). Prints every assumption + WARN. `--inspect` dumps the structure, `--field role=key` forces a key, `--strict` fails on any WARN. | yes, layouts A-D, shuffled names, missing/extra joints, sign flips |
| `interface_to_kit.py` | `interface.json` -> `robots/kits/kit_15dec_*.yaml` + `.report.md` (what it read, gaps) + `.dryrun.yaml` (unmappable terms ignored, dry run ONLY), then runs `obs_spec plan` | yes on 2 mock schemas (80 wide, 7 terms) and one fully mappable |
| `make_mock_kit.py` | writes a MOCK kit: `interface.json`, `reference-R1.json`, `practice.json`, random ONNX 80 -> 23 opset 18 | n/a |
| `mock_runner.py` | MOCK of `runner.py`: ONNX structural gate (single file, opset, names, widths, finite, deterministic, latency) + reference converts. Writes `score.json` with `"mock": true`. **No physics: it cannot say if the robot falls.** | yes, incl. wrong width -> FAIL |

## Day-15 checklist (do in this order)

0. **4090 VM (Ness, first thing):** SSH, `tmux`, start the bootstrap install (about 17 min on a fresh
   box) and `bh smoke` in the background. Do not wait for it.
1. **Read before converting.** `less given.py` (it probably loads the reference: it shows keys, units,
   quaternion order, joint names). `python tools/kit15/ref_json_to_csv.py --in reference-R1.json --inspect`.
2. **Convert:** `python tools/kit15/ref_json_to_csv.py --in reference-R1.json --out runs/r1/ref.csv --robot g1_23`
   Read the ASSUMED and WARN lines against `given.py`. Fix with flags (`--angle_unit`, `--quat_order`,
   `--up_axis`, `--fps`, `--field joint_pos=...`), re-run with `--strict` until it is silent. Then
   `python pipeline/prep_motion.py --input_csv runs/r1/ref.csv --out_dir runs/r1 --robot g1_23 --input_fps <fps>`.
   Watch the lint. A Thai-dance clip with wrist yaw/pitch or waist roll/pitch will lose those joints
   (G1-23 has none): check the WARN "DROPPED" list and how much arm motion that removes.
3. **Interface:** `python tools/kit15/interface_to_kit.py --in interface.json --out robots/kits/kit_15dec_g1_23.yaml`.
   Read `.report.md`. Every gap needs a decision (table above). Fix the YAML by hand where the
   tool guessed (history layout, quaternion order, joint order, `ours:` for odd names).
4. `python robots/obs_spec.py plan --spec robots/kits/kit_15dec_g1_23.yaml` then the runbook steps 3-6.
5. **Before EVERY upload:** the REAL `runner.py` + `practice.json` on the exported ONNX on the VM, then
   `python tools/kit15/mock_runner.py --interface interface.json --onnx policy.onnx --reference reference-R1.json --out out/mock`
   (structural), then `tools/pre_submit.py`. Check `score.json` and `replay.mp4` from the real runner.
6. Submit a safe baseline early (3 attempts per round is unconfirmed), keep a spare ONNX.

## What is NOT covered

- Training with the 80-input layout needs the Playground branch `ness-obsspec` (not in this repo and not
  in the cloud checkout; `obs_spec_env_check.py` needs it and MuJoCo). Not run here.
- No physics here: survival, score and push robustness come only from the real runner.
- Terms we cannot compute (phase etc.) are reported, not implemented.
