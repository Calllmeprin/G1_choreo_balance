# Day 15 runbook: organizer spec -> trained single-file ONNX

Goal: from the moment the starter kit's input spec is in hand to a validated
`policy.onnx` in under 3 hours per robot. Rehearsed on 10-11 Dec with three
fake specs (`robots/kits/rehearsal/`); measured times are at the bottom.

Paths below assume the NUBNIB layout. Set once per shell:

```bash
cd ~/src/G1_choreo_balance-obsspec          # or wherever branch ness/obs-spec is checked out
export MJP_DIR=$HOME/mujoco_playground-obsspec PYTHONPATH=$HOME/mujoco_playground-obsspec
export MUJOCO_PLAYGROUND_LOCAL_DIR=$HOME/mujoco_playground/.local
export PY=$HOME/mujoco_playground/.venv/bin/python TOOLS_PY=$HOME/src/G1_choreo_balance/.venv-tools/bin/python
```

## 0. Before the handover (Q&A list for the organizers)

Ask, because the adapter needs each answer and a wrong guess costs a retrain:

- [ ] Exact term list in concatenation order, size of each, units, frame (pelvis or torso IMU?).
- [ ] Scales applied before the policy (`obs * scale`), and clipping.
- [ ] History: how many frames, per-term (IsaacLab) or whole-vector (legged_gym) stacking, oldest or newest first, and what fills the history at episode start (zeros or the first frame; we fill with the first frame).
- [ ] Joint order of obs and actions (list of names).
- [ ] `joint_pos`: relative to which default pose? Is it ours (`robots/<robot>.yaml`)?
- [ ] Action: offset (`default + scale * a`) or absolute targets; scale; their PD gains; clipping.
- [ ] Is `last_action` the raw policy output or the clipped/scaled one?
- [ ] Quaternion order (wxyz / xyzw), and is `projected_gravity` from the pelvis IMU?
- [ ] Do they normalize obs themselves? (Our ONNX contains its own normalizer.)
- [ ] ONNX: input/output tensor names, shapes, batch dim fixed or dynamic, opset, file name.
- [ ] Control rate (ours is 50 Hz).

## 1. Write the kit file (manual, ~20-40 min)

```bash
cp robots/starter_kit_template.yaml robots/kits/kit_15dec_<robot>.yaml
```

Fill `our_robot`, `joint_order`, `control_hz`, `default_joint_pos`, `action`,
`history*`, `observations` (one line per term: `name`, `dim` per frame,
`scale`, `history`, `clip`, and `ours:` when the name is ambiguous), `onnx`.
Copy names exactly from the kit; mapping is `robots/obs_spec.py ALIASES`.
Examples: `robots/kits/rehearsal/*.yaml`.

## 2. Plan (seconds)

```bash
$TOOLS_PY robots/obs_spec.py plan --spec robots/kits/kit_15dec_<robot>.yaml
```

- `error: ...` -> fix the file; the message says what is not an adapter job.
- `EXPORT ONLY` -> go to 5a (no GPU).
- `RETRAIN` -> 3 and 4.

Read the kit layout table it prints against the kit's documentation, line by
line (offsets, dims, history). This is the one check no test can do for you.

## 3. CPU smoke (~15 s)

```bash
ROBOT=<robot> $PY tools/obs_spec_env_check.py --spec robots/kits/kit_15dec_<robot>.yaml
```

Must print `OK`: training width = plan width, values finite, history slots in
the right order.

## 4. Train + eval + export (GPU)

```bash
nvidia-smi    # nothing else on the GPU: a second job costs +50 % time
KIT_SPEC=robots/kits/kit_15dec_<robot>.yaml ROBOT=<robot> EXPORT=1 \
  pipeline/new_clip.sh <clip.csv> 3000
```

Scratch only (the input changed, so no warm start from earlier checkpoints;
a second clip CAN warm-start from the first kit-trained checkpoint). Time per
iteration at 4096 envs: G1-23 ~0.94 s, R1 ~0.8-1.0 s, so 3000 iters ~45-50 min.
History terms make the input wider; check the measured rate below.

Outputs in `runs/<clip>_<date>/`: `obs_spec_train.json`, `kit_spec.yaml`
(copy), `eval/`, `demo.mp4`, `export/policy_train_layout.onnx` (our layout),
`export/<kit file_name>` (THE deliverable), `export/validate.json`,
`export/deploy_spec.json` (`kit_obs_layout`), and `[stage]` timestamps in
`pipeline.log`.

## 5a. Export-only path (existing checkpoint, ~15 s)

```bash
ROBOT=<robot> $PY pipeline/export_policy.py --motion=<run>/ref.npz \
  --checkpoint=<run>/train/model_2999.pt --out_dir=<new>/export \
  --kit_spec=robots/kits/kit_15dec_<robot>.yaml
$TOOLS_PY tools/onnx_io_adapter.py --onnx <new>/export/policy_train_layout.onnx \
  --spec robots/kits/kit_15dec_<robot>.yaml --out <new>/export/policy.onnx
```

(`--checkpoint` must be trained with our default layout: `with_se` = normal
runs, `without_se` = `NO_SE=1` runs. The plan says which.)

Policy contract on this path: export reads the checkpoint run's `dr.json`
(`<run>/dr.json`) and bakes `lpf` / `cliptargets` if that run trained with
them; the first line says `[export] policy contract: ... (<where from>)`.
Do NOT set `DR_CONTRACT` by hand unless you mean it: a value that disagrees
with `dr.json` is exit 2. A failed export leaves `EXPORT_FAILED.txt` in the
folder and `tools/safety_check.py` refuses every file next to it.

## 6. Validate the deliverable (seconds)

```bash
$TOOLS_PY tools/validate_onnx.py --onnx <run>/export/<file> \
  --spec robots/kits/kit_15dec_<robot>.yaml --realtime_s 30 --json <run>/export/validate.json
```

`PASS` = one self-contained file, kit names/shapes/dtypes, finite and
deterministic, CPU latency in budget. Then the safety gate on the
TRAINING-layout file of the same export (it builds our obs, not the kit's;
`tools/onnx_io_adapter.py` already proved the kit file = adapter + this net):

```bash
$TOOLS_PY tools/safety_check.py --robot <robot> \
  --onnx <run>/export/policy_train_layout.onnx --motion <run>/ref.npz \
  --train_xml runs/mjcf/<robot>_mjcf/<robot>_scene.xml --out_dir <run>/safety
```

It reads `obs_plan.json` next to the file (history, clipping, extra terms) and
refuses the kit file itself (exit 2) instead of feeding it the wrong layout.

With a policy contract (`DR=...,lpf` / `cliptargets`) the low-pass is baked
into `policy_train_layout.onnx` BEFORE the adapter wraps it, at the newest
`last_action` frame of the kit's training layout (not "the last nj values":
kit extras such as projected_gravity come after it). `deploy_spec.json`
`policy_contract.last_action_start/end` says where; export exits 6 if the
env's applied action does not show up there next step. The kit runtime just
feeds the kit output back as its last action.

## 7. If something is off

| Symptom | Fix |
|---|---|
| `kit term 'x' unknown` | add `ours: <term>` or `ours: ignore` |
| `joint SET differs` | wrong `our_robot`, or a new robot (`docs/robot_switch/`) |
| `onnx input width N but the observation list adds up to M` | a `dim` or `history` is wrong in the kit file |
| `policy input width N != training layout M` | checkpoint not trained with this kit (or with the wrong default layout) |
| survival low after training | same as without a kit: more iterations, check the clip; compare with a default-layout run of the same clip |
| `OBS_SPEC is set without KIT_SPEC` | `unset OBS_SPEC` (left over in the shell) |
| export exit 6 `POLICY CONTRACT SLICE WRONG` | the last_action slice is off for this layout; do not ship, report the deploy_spec.json |
| `safety_check`: `sits next to obs_plan.json` | point it at `policy_train_layout.onnx` |

## Rehearsal results (10-11 Dec)

| Kit | Path | Spec -> plan | CPU smoke | Train | Eval+render | Export+adapter+validate | Total machine time |
|---|---|---|---|---|---|---|---|
| A g1_23 reorder/scales | export-only | <1 s | ~10 s | - | - | 13 s | ~25 s |
| B g1_23 no-SE + gravity + history 4 | retrain | <1 s | ~10 s | CPU smoke 2 iters x 16 envs + `DR=robust,smooth,lpf`: OK | OK (CPU, 2 s) | OK, contract baked at obs[343:366], validate PASS | ~1 min CPU smoke (11 Dec, integration branch) |
| C r1 frame-major + xyzw + absolute | retrain | <1 s | ~10 s | TBD | TBD | TBD | TBD |

Budget per spec (retrain path): kit file 20-40 min + checks 5 min + 3000
iterations ~50 min + eval/render/export ~10 min + safety/sim2sim ~15 min
= about 1.5-2 h, leaving margin under 3 h.
