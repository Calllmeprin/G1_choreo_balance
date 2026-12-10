"""Diff an organizer starter-kit interface against our robot config.

On 15 Dec, copy robots/starter_kit_template.yaml, fill in what the starter
kit says (anything unknown can stay null and is reported as "not given"),
then:

    python tools/check_interface.py --spec my_starter_kit.yaml            # vs g1_29
    python tools/check_interface.py --spec kit.yaml --robot g1_23 --no_se # other robot / 154-obs layout

Exit code 0 = everything given in the spec matches, 1 = mismatches (listed),
2 = bad input. --json writes the same findings machine-readably.

Needs only pyyaml (no simulator).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from robots import robot_config  # pylint: disable=g-import-not-at-top,wrong-import-position

# Organizer names we might see -> our actor_obs term name. Extend on the day.
OBS_ALIASES = {
    "command": "command", "motion_command": "command", "ref_joint": "command",
    "ref_joint_pos_vel": "command",
    "motion_anchor_pos_b": "motion_anchor_pos_b", "anchor_pos": "motion_anchor_pos_b",
    "ref_torso_pos": "motion_anchor_pos_b",
    "motion_anchor_ori_b": "motion_anchor_ori_b", "anchor_ori": "motion_anchor_ori_b",
    "ref_torso_ori": "motion_anchor_ori_b",
    "base_lin_vel": "base_lin_vel", "lin_vel": "base_lin_vel",
    "base_ang_vel": "base_ang_vel", "ang_vel": "base_ang_vel", "gyro": "base_ang_vel",
    "imu_ang_vel": "base_ang_vel",
    "joint_pos_rel": "joint_pos_rel", "joint_pos": "joint_pos_rel", "dof_pos": "joint_pos_rel",
    "qpos": "joint_pos_rel",
    "joint_vel": "joint_vel", "dof_vel": "joint_vel", "qvel": "joint_vel",
    "last_action": "last_action", "last_actions": "last_action",
    "prev_action": "last_action", "actions": "last_action", "action": "last_action",
}


class Report:
  """Collects OK / MISMATCH / NOT GIVEN lines per section."""

  def __init__(self):
    self.items: list[dict] = []

  def add(self, section: str, status: str, msg: str, fix: str = ""):
    self.items.append({"section": section, "status": status, "msg": msg,
                       "fix": fix})

  @property
  def mismatches(self) -> list[dict]:
    return [i for i in self.items if i["status"] == "MISMATCH"]

  def text(self) -> str:
    out, section = [], None
    for i in self.items:
      if i["section"] != section:
        section = i["section"]
        out.append(f"\n== {section}")
      line = f"  [{i['status']:9}] {i['msg']}"
      if i["fix"]:
        line += f"\n              -> {i['fix']}"
      out.append(line)
    n = len(self.mismatches)
    out.append(f"\n{'ALL GIVEN FIELDS MATCH' if n == 0 else f'{n} MISMATCH(ES)'}"
               f" ({sum(i['status'] == 'NOT GIVEN' for i in self.items)} field(s) not given)")
    return "\n".join(out)


def _given(spec: dict, *keys) -> Any:
  cur = spec
  for k in keys:
    if not isinstance(cur, dict) or cur.get(k) is None:
      return None
    cur = cur[k]
  return cur


def _diff_joint_order(ours: list[str], theirs: list[str]) -> dict:
  so, st = set(ours), set(theirs)
  return {
      "missing_in_ours": [j for j in theirs if j not in so],   # they have, we don't
      "extra_in_ours": [j for j in ours if j not in st],       # we have, they don't
      "reordered": [j for j in theirs if j in so and
                    [x for x in ours if x in st].index(j) != [x for x in theirs if x in so].index(j)],
  }


def _cmp_per_joint(rep: Report, section: str, key: str, ours: list[float],
                   ours_names: list[str], theirs: Any, theirs_names: list[str] | None,
                   tol: float):
  if theirs is None:
    rep.add(section, "NOT GIVEN", f"{key}")
    return
  if isinstance(theirs, (int, float)):
    theirs = [float(theirs)] * len(theirs_names or ours_names)
  names = theirs_names or ours_names
  if len(theirs) != len(names):
    rep.add(section, "MISMATCH", f"{key}: {len(theirs)} values for {len(names)} joints")
    return
  ours_by = dict(zip(ours_names, ours))
  bad = []
  for n, v in zip(names, theirs):
    if n in ours_by and abs(ours_by[n] - float(v)) > tol:
      bad.append(f"{n}: ours {ours_by[n]:.4g} vs {float(v):.4g}")
  if bad:
    rep.add(section, "MISMATCH", f"{key} differs on {len(bad)} joint(s): "
            + "; ".join(bad[:6]) + (" ..." if len(bad) > 6 else ""),
            f"update robots/<robot>.yaml (and the Playground device) to the kit's {key}")
  else:
    rep.add(section, "OK", f"{key} matches on all shared joints (tol {tol})")


def check(robot: robot_config.RobotConfig, spec: dict,
          has_state_estimation: bool = True, tol: float = 1e-3) -> Report:
  rep = Report()
  ours_names = robot.joint_names

  # --- Robot + joints -------------------------------------------------------
  sec = "Robot / joints"
  rep.add(sec, "INFO", f"ours: {robot.name} ({robot.nj} joints);"
          f" kit: {spec.get('robot') or 'not given'}")
  theirs_names = _given(spec, "joint_order")
  n_theirs = _given(spec, "num_joints") or (len(theirs_names) if theirs_names else None)
  if n_theirs is None:
    rep.add(sec, "NOT GIVEN", "num_joints / joint_order")
  elif n_theirs != robot.nj:
    rep.add(sec, "MISMATCH", f"joint count: ours {robot.nj}, kit {n_theirs}",
            "different robot: new robots/<name>.yaml, Playground device+task,"
            " retarget target, train from scratch (no warm start)")
  else:
    rep.add(sec, "OK", f"joint count {robot.nj}")
  if theirs_names:
    d = _diff_joint_order(ours_names, theirs_names)
    if d["missing_in_ours"]:
      rep.add(sec, "MISMATCH", f"kit joints we do not have: {d['missing_in_ours']}")
    if d["extra_in_ours"]:
      rep.add(sec, "MISMATCH", f"our joints not in kit: {d['extra_in_ours']}")
    if d["reordered"]:
      rep.add(sec, "MISMATCH", f"same joints, different order (first few:"
              f" {d['reordered'][:5]})",
              "permute obs joint blocks + action at export, or reorder the config"
              " (re-export only; no retraining if the set is identical)")
    if not any(d.values()):
      rep.add(sec, "OK", "joint names and order identical")
  else:
    rep.add(sec, "NOT GIVEN", "joint_order (names)")

  for key, attr in (("default_joint_pos", "default_joint_pos"), ("kp", "kp"),
                    ("kd", "kd"), ("effort_limit", "effort_limit")):
    _cmp_per_joint(rep, sec, key, getattr(robot, attr), ours_names,
                   _given(spec, key), theirs_names, tol)

  # --- Timing --------------------------------------------------------------
  sec = "Timing"
  hz = _given(spec, "control_hz")
  if hz is None:
    rep.add(sec, "NOT GIVEN", "control_hz")
  elif abs(float(hz) - robot.control_hz) > 1e-6:
    rep.add(sec, "MISMATCH", f"control rate: ours {robot.control_hz} Hz, kit {hz} Hz",
            "change the task's _CONTROL_TIMESTEP / decimation and retrain")
  else:
    rep.add(sec, "OK", f"control rate {hz} Hz")

  # --- Action --------------------------------------------------------------
  sec = "Action"
  adim = _given(spec, "action", "dim")
  if adim is None:
    rep.add(sec, "NOT GIVEN", "action.dim")
  elif adim != robot.action_dim:
    rep.add(sec, "MISMATCH", f"action dim: ours {robot.action_dim}, kit {adim}")
  else:
    rep.add(sec, "OK", f"action dim {adim}")
  atype = _given(spec, "action", "type")
  ours_type = robot.raw["action"]["type"]
  if atype is None:
    rep.add(sec, "NOT GIVEN", f"action.type (ours: {ours_type},"
            " q_target = default + scale * a)")
  elif atype != ours_type:
    rep.add(sec, "MISMATCH", f"action type: ours {ours_type}, kit {atype}",
            "if kit wants absolute targets: wrap the exported net as"
            " default + scale*a (export-only); torques need retraining")
  else:
    rep.add(sec, "OK", f"action type {atype}")
  _cmp_per_joint(rep, sec, "action_scale", robot.action_scale, ours_names,
                 _given(spec, "action", "scale"), theirs_names, tol)

  # --- Observations --------------------------------------------------------
  sec = f"Observations (ours: has_state_estimation={has_state_estimation})"
  ours_layout = robot.actor_obs_layout(has_state_estimation)
  ours_dim = sum(n for _, n in ours_layout)
  obs = _given(spec, "observations")
  total = _given(spec, "obs_dim")
  if obs:
    total = total or sum(int(o["dim"]) for o in obs)
  if total is None:
    rep.add(sec, "NOT GIVEN", f"obs_dim / observations (ours {ours_dim})")
  elif total != ours_dim:
    other = robot.actor_obs_dim(not has_state_estimation)
    hint = (f" (our other layout, has_state_estimation={not has_state_estimation},"
            f" is {other}: {'MATCHES - use that flag' if other == total else 'no match either'})")
    rep.add(sec, "MISMATCH", f"actor obs width: ours {ours_dim}, kit {total}{hint}")
  else:
    rep.add(sec, "OK", f"actor obs width {total}")
  if obs:
    ours_by = dict(ours_layout)
    mapped = []
    for o in obs:
      ours_name = OBS_ALIASES.get(o["name"], o["name"])
      mapped.append(ours_name)
      if ours_name not in ours_by:
        rep.add(sec, "MISMATCH", f"kit term '{o['name']}' ({o['dim']}) has no"
                " counterpart in our obs", "add it to the task's actor obs + config, retrain")
      elif ours_by[ours_name] != int(o["dim"]):
        rep.add(sec, "MISMATCH", f"term '{o['name']}'->{ours_name}: ours"
                f" {ours_by[ours_name]}, kit {o['dim']}")
      else:
        rep.add(sec, "OK", f"term '{o['name']}' -> {ours_name} ({o['dim']})")
    for name, _ in ours_layout:
      if name not in mapped:
        rep.add(sec, "MISMATCH", f"our term '{name}' is not in the kit",
                "remove from actor obs (retrain) - the kit decides the features")
    shared_kit = [m for m in mapped if m in ours_by]
    shared_ours = [n for n, _ in ours_layout if n in mapped]
    if shared_kit != shared_ours:
      rep.add(sec, "MISMATCH", f"term order differs: kit {shared_kit} vs ours {shared_ours}",
              "reorder concatenation (export-time permutation is enough if the"
              " set and sizes are identical)")
    noise = [o["name"] for o in obs if o.get("normalized_by_kit")]
    if noise:
      rep.add(sec, "INFO", f"kit normalizes {noise} itself; our ONNX already"
              " contains the obs normalizer -> risk of double normalization")

  # --- ONNX ---------------------------------------------------------------
  sec = "ONNX"
  ours_onnx = robot.onnx_spec(has_state_estimation)
  for kind in ("inputs", "outputs"):
    theirs = _given(spec, "onnx", kind)
    if theirs is None:
      rep.add(sec, "NOT GIVEN", f"onnx.{kind}")
      continue
    ours = ours_onnx[kind]
    if len(theirs) != len(ours):
      rep.add(sec, "MISMATCH", f"{kind}: ours {len(ours)} tensor(s), kit {len(theirs)}",
              "wrap the policy in an export module with the kit's signature")
    for o, t in zip(ours, theirs):
      for field in ("name", "dtype", "shape"):
        tv = t.get(field)
        if tv is None:
          rep.add(sec, "NOT GIVEN", f"{kind} {o['name']}.{field}")
          continue
        ov = o[field]
        if field == "shape":  # null / string in kit = dynamic, matches anything
          same = len(tv) == len(ov) and all(
              isinstance(a, str) or a is None or isinstance(b, str) or a == b
              for a, b in zip(tv, ov))
        else:
          same = tv == ov
        if same:
          rep.add(sec, "OK", f"{kind} {field}: {tv}")
        else:
          rep.add(sec, "MISMATCH", f"{kind} {field}: ours {ov}, kit {tv}",
                  "rename/cast/reshape in export (input_names/output_names,"
                  " dtype, dynamic_axes)")
  for key in ("opset", "max_latency_ms", "file_name"):
    v = _given(spec, "onnx", key)
    rep.add(sec, "INFO" if v is not None else "NOT GIVEN",
            f"onnx.{key}" + (f" = {v} (checked by tools/validate_onnx.py)" if v is not None else ""))
  return rep


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--spec", required=True, help="starter-kit YAML/JSON")
  p.add_argument("--robot", default=None, help="robots/<name>.yaml (default $ROBOT or g1_29)")
  p.add_argument("--no_se", action="store_true",
                 help="compare against our has_state_estimation=False layout (154 for g1_29)")
  p.add_argument("--tol", type=float, default=1e-3, help="tolerance for per-joint numbers")
  p.add_argument("--json", default=None, help="also write findings here")
  args = p.parse_args(argv)
  try:
    spec = robot_config._read_structured(args.spec)  # pylint: disable=protected-access
    robot = robot_config.load(args.robot)
  except (OSError, ValueError) as e:
    print(f"error: {e}", file=sys.stderr)
    return 2
  rep = check(robot, spec or {}, not args.no_se, args.tol)
  print(f"Interface check: kit '{args.spec}' vs robots/{os.path.basename(robot.path)}")
  print(rep.text())
  if args.json:
    with open(args.json, "w") as f:
      json.dump({"robot": robot.name, "spec": args.spec, "items": rep.items,
                 "mismatches": len(rep.mismatches)}, f, indent=2)
  return 1 if rep.mismatches else 0


if __name__ == "__main__":
  sys.exit(main())
