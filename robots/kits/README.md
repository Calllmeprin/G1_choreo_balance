# Organizer observation specs ("kits")

The organizers fix the policy's input features (starter kit, 15 Dec). We
write what they say into ONE YAML file here, in the format of
`robots/starter_kit_template.yaml`. That file drives everything:

| Step | Reads the kit file |
|---|---|
| `robots/obs_spec.py plan` | says **export-only** or **retrain**, shows the kit layout |
| `tools/obs_spec_env_check.py` | CPU smoke: env builds the training layout, history order right |
| `KIT_SPEC=... pipeline/new_clip.sh` | train / eval / render / export in the kit's layout |
| `tools/onnx_io_adapter.py` | wraps the trained net in the kit's I/O, one `.onnx` file |
| `tools/validate_onnx.py --spec` | the kit's ONNX signature, single file, latency |
| `tools/check_interface.py --spec` | field-by-field diff vs our robot config (info) |

Step-by-step for the day: `docs/day15_obs_runbook.md`.

## How it works

```
kit vector --[Gather, Mul, Add]--> our training layout --> trained net
           --> our actions --[Gather, Mul, Add]--> kit actions
```

Training uses our own term definitions (Playground branch `ness-obsspec`,
`OBS_SPEC`), in our default order where possible, unscaled, term-major history
oldest first. Everything that is a re-indexing or a known affine map is done
by the adapter inside the ONNX, so it costs no retraining:

- term order, term names, joint order, per-term `scale`
- `history_layout` frame-major vs term-major, `history_order`
- quaternion `wxyz` / `xyzw`
- a kit `default_joint_pos` different from ours (for `joint_pos_rel`)
- action convention: `action.scale`, `default_joint_pos` offset, or
  `joint_position_absolute`
- kit terms the policy does not need: `ours: ignore`

**Export-only** (no GPU) when the kit's term set and history equal one of our
default layouts (`with_se` 8 terms or `without_se` 6 terms): existing
checkpoints are reused. Anything else is **retrain from scratch** with
`KIT_SPEC` set (warm start only from a checkpoint trained with the same kit).

Not handled by the adapter (`plan` stops with an error that says so): a joint
SET different from our robot (another robot: `robots/<name>.yaml` + Playground
variant), another control rate, torque actions, a quantity no term computes
(add a term in the Playground `_spec_term_factories` + `TERMS` here, or
`ours: ignore`), two kit terms mapped to the same term, multi-tensor ONNX I/O.

## Terms we can produce

`robots/obs_spec.py` `TERMS` (sizes per frame, `nj` = joints):

| term | size | meaning |
|---|---|---|
| `command` | 2nj | ref joint pos + ref joint vel |
| `ref_joint_pos`, `ref_joint_vel` | nj | the two halves of `command` |
| `motion_anchor_pos_b` | 3 | ref torso pos in robot torso frame (needs state estimation) |
| `motion_anchor_ori_b` | 6 | ref torso rotation in robot torso frame, 2 matrix columns |
| `base_lin_vel` | 3 | pelvis IMU linear velocity (needs state estimation) |
| `base_ang_vel` | 3 | pelvis IMU gyro |
| `projected_gravity` | 3 | gravity unit vector in pelvis frame |
| `base_quat` | 4 | pelvis orientation, wxyz, w >= 0 |
| `joint_pos_rel` | nj | q - default_joint_pos |
| `joint_pos_abs` | nj | q |
| `joint_vel` | nj | qdot |
| `last_action` | nj | previous output (in the kit's action convention on the kit side) |

## Rehearsal kits (fake, 10 Dec)

| file | robot | path | what it exercises |
|---|---|---|---|
| `rehearsal/A_g1_23_reorder_scales.yaml` | g1_23 | export-only | term order, names, joint order by type, scales, default pose 0, action scale 0.25, ignored term |
| `rehearsal/B_g1_23_no_se_gravity_history.yaml` | g1_23 | retrain | no lin vel / anchor pos, + projected gravity, split command, history 4 term-major, clip |
| `rehearsal/C_r1_frame_major_quat_abs.yaml` | r1 | retrain | frame-major history 2 newest-first, reversed joints, xyzw quat, qpos, absolute action |
| `rehearsal/D_g1_23_split_command_v1.yaml` | g1_23 | export-only | fake starter kit V1 (`tools/rehearsal/`): `command` split into ref_joint_pos + ref_joint_vel, Unitree-like default pose, uniform action scale 0.25 |
| `rehearsal/E_r1_frame_major_newest_xyzw_opset17.yaml` | r1 | retrain | fake starter kit V2: history 3 frame-major newest-first, xyzw, qpos, absolute, dynamic batch, opset 17 (adapter down-converts 18 -> 17) |

`tools/test_obs_spec.py` checks each one against an independent model of the
kit's conventions (physics -> kit vector vs physics -> our vector).
