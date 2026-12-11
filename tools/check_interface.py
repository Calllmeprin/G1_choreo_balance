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
from robots import obs_spec  # pylint: disable=g-import-not-at-top,wrong-import-position
from robots import robot_config  # pylint: disable=g-import-not-at-top,wrong-import-position

# Organizer names -> our actor_obs term: one table, shared with the obs-spec
# compiler (robots/obs_spec.py). A kit term's own `ours:` key wins.
OBS_ALIASES = obs_spec.ALIASES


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
                   tol: float, rel: float = 0.0):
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
    # rel: published gains are rounded (99.1 for 99.098...); that is no mismatch.
    if n in ours_by and abs(ours_by[n] - float(v)) > max(tol, rel * abs(ours_by[n])):
      bad.append(f"{n}: ours {ours_by[n]:.4g} vs {float(v):.4g}")
  if bad:
    rep.add(section, "MISMATCH", f"{key} differs on {len(bad)} joint(s): "
            + "; ".join(bad[:6]) + (" ..." if len(bad) > 6 else ""),
            f"update robots/<robot>.yaml (and the Playground device) to the kit's {key}")
  else:
    rep.add(section, "OK", f"{key} matches on all shared joints (tol {tol}"
            + (f", rel {rel:g})" if rel else ")"))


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
              "export-only: tools/onnx_io_adapter.py permutes obs joint blocks +"
              " actions inside the ONNX (no retraining if the set is identical)")
    if not any(d.values()):
      rep.add(sec, "OK", "joint names and order identical")
  else:
    rep.add(sec, "NOT GIVEN", "joint_order (names)")

  for key, attr in (("default_joint_pos", "default_joint_pos"), ("kp", "kp"),
                    ("kd", "kd"), ("effort_limit", "effort_limit")):
    _cmp_per_joint(rep, sec, key, getattr(robot, attr), ours_names,
                   _given(spec, key), theirs_names, tol,
                   rel=GAIN_REL_TOL if key in ("kp", "kd", "effort_limit") else 0.0)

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
      ours_name = o.get("ours") or OBS_ALIASES.get(o["name"], o["name"])
      mapped.append(ours_name)
      if ours_name == obs_spec.IGNORE:
        rep.add(sec, "INFO", f"kit term '{o['name']}' ({o['dim']}) is ignored by the policy")
      elif ours_name not in ours_by:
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
              "export-only: robots/obs_spec.py + tools/onnx_io_adapter.py permute"
              " it inside the ONNX (no retrain if the set and sizes are identical)")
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
  _soften_adapter_items(rep, robot, spec)
  return rep


GAIN_REL_TOL = 0.01   # 1 %: kits publish rounded gains
# MISMATCH lines that robots/obs_spec.py + tools/onnx_io_adapter.py turn into
# Gather/Mul/Add inside the ONNX. Physics (gains, rate, joint set, action dim)
# is never softened.
_ADAPTER_PREFIXES = ("same joints, different order", "default_joint_pos differs",
                     "action_scale differs",
                     "action type: ours joint_position_offset, kit joint_position_absolute",
                     "actor obs width", "kit term '", "our term '", "term order differs",
                     "inputs name", "inputs shape", "outputs name", "outputs shape")


def _soften_adapter_items(rep: Report, robot: robot_config.RobotConfig, spec: dict) -> None:
  """If the kit compiles (obs_spec.resolve), adapter-handled MISMATCHes become ADAPTER.

  Before this, Prince's 10:00 check told him to 'update robots/<robot>.yaml'
  or 'retrain' for a different default pose / action scale / term order that
  the plan handles EXPORT ONLY in 15 s (rehearsal 11 Dec, fake kit V1).
  """
  if not spec.get("observations"):
    return
  try:
    plan = obs_spec.resolve(spec, robot, "<check_interface>")
  except Exception as e:  # pylint: disable=broad-except
    rep.add("Obs plan (robots/obs_spec.py)", "INFO",
            f"kit does not compile, mismatches stay as they are: {e}"[:400])
    return
  verdict = ("EXPORT ONLY (existing checkpoints)" if not plan.retrain_needed
             else "RETRAIN with KIT_SPEC")
  n = 0
  for i in rep.items:
    if i["status"] == "MISMATCH" and i["msg"].startswith(_ADAPTER_PREFIXES):
      i["status"], i["fix"] = "ADAPTER", f"handled inside the ONNX by the adapter; plan: {verdict}"
      n += 1
  rep.add("Obs plan (robots/obs_spec.py)", "INFO",
          f"kit compiles: {verdict}; {n} item(s) marked ADAPTER are not to be fixed by hand")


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
