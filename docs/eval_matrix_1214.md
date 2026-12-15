# Eval matrix (14 Dec, sim only)

`tools/eval_matrix.py`: one ONNX + one ref.npz, one perturbation at a time plus combined cells,
20 seeds each, MuJoCo CPU. `tools/eval_matrix_all.sh` runs it on the baseline and every Thai run.
Outputs: `runs/eval_matrix_1214/<name>/{matrix.md,score.json}` (not committed).

**The score is a PROXY**: clip fraction survived x (0.5 exp(-body_err/0.10) + 0.5 exp(-joint_rms/0.30)) x 100.
The organizers' formula is not known. Change it with `--score file.json`.

| policy | nominal | mean | min | worst cells |
|---|---:|---:|---:|---|
| dance1 model_7200 (baseline, own clip) | 66.8 | 64.7 | 34.0 | combined_hard, push_x1.5, push_x2.0 |
| thai_deep_knee final | 68.1 | 66.3 | 46.7 | combined_hard, push_x2.0, combined_mild |
| thai_single_leg final | 56.2 | 54.0 | 37.1 | combined_hard, push_x2.0, push_x1.5 |

## Found
- Survival is 1.00 in almost every single-factor cell for friction, mass, gains, latency, noise.
- `combined_hard` is the weak cell (survival 0.30 dance1, 0.40 single_leg, 0.70 deep_knee).
  Leave-one-out: removing low friction (x0.5) recovers most (0.95 dance1, 1.00 deep_knee), then push x1.5.
  20 seeds, so differences of about 0.2 are noise.
- single_leg never lifts the foot (lift -0.13) although it survives. Survival does not show this.
- Motor strength x0.6 has no effect; x0.3 falls (info only).
- Slope cells are info only: the floor tilts but the reference stays flat, so travelling clips fall on a height check.

## Proposed for the 15 Dec fine-tune (not tested)
1. Keep the DR ranges. Friction 0.2-1.25 is already in training; the weak point is low friction together with pushes.
2. Pick the checkpoint by this matrix (combined_hard first), not by nominal survival.
3. If the clip lifts a foot: train with `FEET_Z_TERM=0.12` and check the lift column.
4. No motor-strength or slope DR until the organizers' practice.json shows they matter.

## Not covered
Organizer runner.py, 80-input layout (use `--obs_spec` with a kit-layout export), yaw offset, bumps,
real robot. The matrix uses our fall rules, not the organizers'.

## Later the same day
The table above is the first pass. Results for all runs are in `docs/thai_pretrain_1214.md`.
Slope cells tilt the floor; an earlier version had no effect because MuJoCo ignored the new geom quat.
