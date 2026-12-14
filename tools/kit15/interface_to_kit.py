"""Organizer interface.json -> our kit YAML (robots/starter_kit_template.yaml) + a plan dry run.

The real interface.json arrives on 15 Dec and its schema is unknown. This tool
searches the JSON for what the template needs (obs terms with sizes, joint order,
action dim/scale/type, control rate, default pose, ONNX names/opset), writes the
kit YAML, lists everything it could NOT find or could not map to a term of ours,
and runs `robots/obs_spec.py` on the result:

  python tools/kit15/interface_to_kit.py --in interface.json --out robots/kits/kit_15dec_g1_23.yaml \
      [--robot g1_23] [--field terms=<key>] [--strict]

Writes: <out> (honest: unmappable terms are left unmapped, so `obs_spec plan` errors
on it), <out>.dryrun.yaml (same, unmappable terms set to `ours: ignore` ONLY to show
the rest of the flow works; never train or submit with it), <out>.report.md.
Exit 0 = kit file complete and `obs_spec plan` accepts it, 1 = gaps (listed), 2 = bad input.

Always read the written YAML against the organizers' documentation; every field it
filled in says where it came from in the report. Needs pyyaml + numpy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from robots import obs_spec, robot_config  # pylint: disable=wrong-import-position

NAME_KEYS = ["name", "term", "key", "id", "feature", "label"]
DIM_KEYS = ["dim", "size", "dims", "width", "length", "num", "n", "shape", "count"]
TERM_LIST_KEYS = ["terms", "observations", "observation_terms", "obs_terms", "features", "inputs",
                  "obs", "observation", "layout", "components", "groups", "observation_layout"]
OBS_CONTEXT = ("obs", "input", "feature", "state")
JOINT_KEYS = ["joint_names", "joint_order", "actuated_joints", "dof_names", "joints", "motor_names",
              "action_joint_names", "joint_list"]
HISTORY_KEYS = ["history", "history_length", "obs_history", "num_history", "stack", "frames_stacked"]


def _lower(d: dict) -> dict:
  return {str(k).lower(): k for k in d}


def _walk(node, path=()):
  """All (path, value) pairs, depth first."""
  yield path, node
  if isinstance(node, dict):
    for k, v in node.items():
      yield from _walk(v, path + (str(k),))
  elif isinstance(node, list):
    for i, v in enumerate(node[:200]):
      yield from _walk(v, path + (f"[{i}]",))


def _find_key(doc, names: list[str], types=(object,), want=None):
  """First (path, value) whose last key is in names (priority by names order), value passes want()."""
  hits = []
  for path, v in _walk(doc):
    if path and path[-1].lower() in names and isinstance(v, types) and (want is None or want(v)):
      hits.append((names.index(path[-1].lower()), len(path), path, v))
  hits.sort(key=lambda h: (h[0], h[1]))
  return (hits[0][2], hits[0][3]) if hits else (None, None)


def _dim_of(v) -> int | None:
  if isinstance(v, bool):
    return None
  if isinstance(v, int):
    return v
  if isinstance(v, list) and v and all(isinstance(x, int) for x in v):
    return int(math.prod(v)) if len(v) > 1 else int(v[0])
  return None


def _term_from_obj(name, obj) -> dict | None:
  if isinstance(obj, (int, list)) and _dim_of(obj):
    return {"name": str(name), "dim": _dim_of(obj)}
  if not isinstance(obj, dict):
    return None
  low = _lower(obj)
  dim = None
  for k in DIM_KEYS:
    if k in low and _dim_of(obj[low[k]]):
      dim = _dim_of(obj[low[k]])
      break
  if dim is None:
    return None
  t = {"name": str(name), "dim": dim}
  for src, dst in (("scale", "scale"), ("scales", "scale"), ("obs_scale", "scale"), ("clip", "clip"),
                   ("clip_range", "clip"), ("clip_observations", "clip")):
    if src in low and obj[low[src]] is not None:
      v = obj[low[src]]
      if dst == "clip" and isinstance(v, (int, float)):
        v = [-float(v), float(v)]
      t[dst] = v
  for k in HISTORY_KEYS:
    if k in low and isinstance(obj[low[k]], int) and not isinstance(obj[low[k]], bool):
      t["history"] = obj[low[k]]
  return t


def find_terms(doc, forced: str | None, notes: list[str]) -> list[dict]:
  """The ordered observation term list. Tries (1) a forced key, (2) list of dicts with a
  name + size, (3) dict name -> size/object, under keys that look like observation."""
  cands = []
  for path, v in _walk(doc):
    if not path:
      continue
    key = path[-1].lower()
    ctx = any(c in "/".join(path).lower() for c in OBS_CONTEXT)
    if forced and path[-1] != forced:
      continue
    terms = None
    if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
      tt = []
      for x in v:
        low = _lower(x)
        nk = next((low[k] for k in NAME_KEYS if k in low and isinstance(x[low[k]], str)), None)
        t = _term_from_obj(x[nk], x) if nk else None
        if t is None:
          tt = []
          break
        tt.append(t)
      terms = tt or None
    elif isinstance(v, dict) and v:
      tt = []
      for k, x in v.items():
        t = _term_from_obj(k, x)
        if t is None:
          tt = []
          break
        tt.append(t)
      terms = tt or None
    if terms and len(terms) >= 2:
      score = (key in TERM_LIST_KEYS) * 2 + ctx + len(terms) * 0.01
      cands.append((score, path, terms))
  if not cands:
    return []
  cands.sort(key=lambda c: -c[0])
  notes.append(f"obs terms read from '{'/'.join(cands[0][1])}' ({len(cands[0][2])} terms)"
               + (f"; {len(cands) - 1} other candidate list(s) ignored: "
                  + ", ".join("/".join(c[1]) for c in cands[1:4]) if len(cands) > 1 else ""))
  return cands[0][2]


def _per_joint(v, order: list[str] | None):
  """dict name->value or list -> list in `order` (or as given)."""
  if isinstance(v, dict) and order:
    low = {str(k).lower(): x for k, x in v.items()}
    try:
      return [low[j.lower()] for j in order]
    except KeyError:
      return None
  if isinstance(v, list) and all(isinstance(x, (int, float)) for x in v):
    return v
  return None


def _action_type(s) -> str | None:
  s = str(s).lower()
  if "torque" in s or "effort" in s:
    return "torque"
  if "abs" in s or "target" in s and "offset" not in s and "delta" not in s:
    return "joint_position_absolute"
  if any(x in s for x in ("offset", "delta", "residual", "relative", "scaled")):
    return "joint_position_offset"
  if "position" in s or "pos" in s:
    return "joint_position_absolute"
  return None


def build_kit(doc, robot_hint: str | None, forced_terms: str | None):
  """Returns (kit dict, report lines list, gaps list)."""
  src: list[str] = []
  gaps: list[str] = []
  kit: dict = {"robot": None, "our_robot": None, "num_joints": None, "joint_order": None,
               "control_hz": None, "default_joint_pos": None, "kp": None, "kd": None,
               "effort_limit": None, "action": {"dim": None, "type": None, "scale": None},
               "history": 0, "history_layout": "term_major", "history_order": "oldest_first",
               "obs_dim": None, "observations": None,
               "onnx": {"file_name": None, "opset": None, "max_latency_ms": None, "inputs": None,
                        "outputs": None}}

  p, v = _find_key(doc, ["robot", "robot_name", "model", "platform"], (str,))
  if p is None:
    p, v = _find_key(doc, ["name"], (str,))
  kit["robot"] = v
  # joints: longest string list under a joint-ish key
  best = None
  for path, x in _walk(doc):
    if path and path[-1].lower() in JOINT_KEYS and isinstance(x, list) and x and all(isinstance(s, str) for s in x):
      if best is None or len(x) > len(best[1]):
        best = (path, x)
  order = best[1] if best else None
  if order:
    kit["joint_order"] = list(order)
    kit["num_joints"] = len(order)
    src.append(f"joint_order <- '{'/'.join(best[0])}' ({len(order)} joints)")
  else:
    gaps.append("joint order not found: obs/action joint order is then ASSUMED to be ours")

  p, v = _find_key(doc, ["control_hz", "policy_hz", "control_frequency", "policy_frequency", "policy_rate_hz",
                         "control_rate", "rate_hz", "frequency"], (int, float))
  if v:
    kit["control_hz"] = float(v)
    src.append(f"control_hz <- '{'/'.join(p)}'")
  else:
    p, dt = _find_key(doc, ["control_dt", "policy_dt", "dt"], (float,))
    if dt and 0 < dt < 1:
      kit["control_hz"] = round(1 / dt, 3)
      src.append(f"control_hz <- 1/'{'/'.join(p)}' = {kit['control_hz']}")
    else:
      gaps.append("control_hz not found")

  for key, aliases in (("default_joint_pos", ["default_joint_pos", "default_joint_positions", "default_pose",
                                              "init_joint_pos", "init_pos", "nominal_joint_pos", "default_dof_pos"]),
                       ("kp", ["kp", "stiffness", "p_gain", "kp_gains"]),
                       ("kd", ["kd", "damping", "d_gain", "kd_gains"]),
                       ("effort_limit", ["effort_limit", "torque_limit", "effort_limits", "torque_limits"])):
    p, v = _find_key(doc, aliases, (dict, list, int, float))
    if v is None:
      continue
    val = v if isinstance(v, (int, float)) else _per_joint(v, order)
    if val is not None:
      kit[key] = val
      src.append(f"{key} <- '{'/'.join(p)}'")
    else:
      gaps.append(f"{key} found at '{'/'.join(p)}' but could not be put in joint order")

  # action
  ap, av = _find_key(doc, ["action", "actions", "action_space", "output", "outputs"], (dict,))
  if av:
    low = _lower(av)
    for k in ("dim", "size", "num_actions", "action_dim", "n"):
      if k in low and isinstance(av[low[k]], int):
        kit["action"]["dim"] = av[low[k]]
    shp = av.get(low.get("shape", ""), None) if "shape" in low else None
    if kit["action"]["dim"] is None and shp:
      kit["action"]["dim"] = _dim_of(shp[-1:] if isinstance(shp, list) else shp)
    for k in ("scale", "action_scale", "scales"):
      if k in low:
        kit["action"]["scale"] = av[low[k]]
    for k in ("type", "mode", "kind", "convention", "target", "desc", "description", "control_mode"):
      if k in low and isinstance(av[low[k]], str) and _action_type(av[low[k]]):
        kit["action"]["type"] = _action_type(av[low[k]])
        break
    src.append(f"action <- '{'/'.join(ap)}'")
  if kit["action"]["dim"] is None:
    p, v = _find_key(doc, ["num_actions", "action_dim", "n_actions", "action_size"], (int,))
    if v:
      kit["action"]["dim"] = v
  if kit["action"]["scale"] is None:
    p, v = _find_key(doc, ["action_scale"], (int, float, list, dict))
    if v is not None:
      kit["action"]["scale"] = _per_joint(v, order) if isinstance(v, dict) else v
  if kit["action"]["type"] is None:
    p, v = _find_key(doc, ["action_type", "action_mode", "control_mode", "action_convention"], (str,))
    if v:
      kit["action"]["type"] = _action_type(v)
  if kit["action"]["dim"] is None:
    gaps.append("action dim not found")
  if kit["action"]["type"] is None:
    gaps.append("action type (offset vs absolute) not found: obs_spec assumes joint_position_offset")
  if kit["action"]["scale"] is None:
    gaps.append("action scale not found: obs_spec assumes OURS (check robots/<robot>.yaml action_scale)")

  # observation
  notes: list[str] = []
  terms = find_terms(doc, forced_terms, notes)
  src.extend(notes)
  if terms:
    kit["observations"] = terms
  else:
    gaps.append("NO OBSERVATION TERM LIST found: pass --field terms=<key>, or write `observations:` by hand")
  p, v = _find_key(doc, ["obs_dim", "observation_dim", "input_dim", "num_obs", "num_observations",
                         "num_inputs", "n_obs", "obs_size", "observation_size"], (int,))
  if v:
    kit["obs_dim"] = v
    src.append(f"obs_dim <- '{'/'.join(p)}' = {v}")
  p, v = _find_key(doc, HISTORY_KEYS, (int,))
  if v is not None and not isinstance(v, bool) and not (terms and any("history" in t for t in terms)):
    kit["history"] = v if v > 0 else 0
    src.append(f"global history <- '{'/'.join(p)}' = {v} (assumed to mean PAST frames; if it means total frames "
               "incl. current, subtract 1)")
  _, lay = _find_key(doc, ["history_layout", "stacking", "stack_order", "history_format"], (str,))
  if lay:
    kit["history_layout"] = "frame_major" if "frame" in lay.lower() or "flat" in lay.lower() else "term_major"
    src.append(f"history_layout <- '{lay}'")
  _, hord = _find_key(doc, ["history_order"], (str,))
  if hord:
    kit["history_order"] = "newest_first" if "new" in hord.lower() else "oldest_first"

  # onnx
  op, ov = _find_key(doc, ["opset", "onnx_opset", "opset_version"], (int,))
  kit["onnx"]["opset"] = ov
  _, fn = _find_key(doc, ["file_name", "filename", "onnx_file", "model_file", "policy_file"], (str,))
  kit["onnx"]["file_name"] = fn
  for io, keys in (("inputs", ["input_name", "obs_name", "input_names"]), ("outputs", ["output_name", "action_name", "output_names"])):
    _, nm = _find_key(doc, keys, (str, list))
    if nm:
      nm = nm[0] if isinstance(nm, list) else nm
      dim = kit["obs_dim"] if io == "inputs" else kit["action"]["dim"]
      kit["onnx"][io] = [{"name": nm, "dtype": "float32", "shape": ["batch", dim] if dim else None}]
  if not kit["onnx"]["inputs"]:
    gaps.append("ONNX input/output tensor names not found: validate_onnx will skip the name check")
  if kit["onnx"]["opset"] is None:
    gaps.append("ONNX opset not found (briefing says 18)")
  elif kit["onnx"]["opset"] != 18:
    gaps.append(f"opset {kit['onnx']['opset']} differs from briefing's 18: adapter exports at the kit's value")

  # our robot
  found = None
  for name in ("g1_23", "r1", "r1_26", "g1_29"):
    try:
      r = robot_config.load(name)
    except Exception:  # pylint: disable=broad-except
      continue
    if order and sorted(order) == sorted(r.joint_names):
      found = name
      break
  if found is None and kit["action"]["dim"]:
    by_dim = {23: "g1_23", 24: "r1", 26: "r1_26", 29: "g1_29"}
    found = robot_hint or by_dim.get(kit["action"]["dim"])
    if found:
      src.append(f"our_robot <- action dim {kit['action']['dim']} (joint names did not match exactly)")
  kit["our_robot"] = robot_hint or found
  if kit["our_robot"] is None:
    gaps.append("our_robot unknown: pass --robot")
  if kit["num_joints"] is None and kit["our_robot"]:
    kit["num_joints"] = robot_config.load(kit["our_robot"]).nj
  return {k: v for k, v in kit.items()}, src, gaps


def classify_terms(kit: dict) -> tuple[list[dict], list[dict]]:
  """(mapped, unmapped) kit terms against obs_spec.ALIASES / terms."""
  mapped, unmapped = [], []
  for t in kit.get("observations") or []:
    ours = t.get("ours") or obs_spec.ALIASES.get(str(t["name"]).lower())
    (mapped if ours else unmapped).append(t)
  return mapped, unmapped


GAP_HINTS = (
    (("phase", "clock", "time", "progress"), "needs a NEW env term (motion phase). Not ignorable: without a reference "
     "input the policy must know where in the dance it is. Playground change + scratch retrain."),
    (("command", "cmd", "vel_cmd", "velocity"), "a locomotion command; for a tracking policy `ours: ignore` is OK only "
     "if the organizers feed a constant"),
    (("ref", "target", "motion", "future"), "reference-motion input in a form we have no term for; see docs/kit15_day15.md"),
)


def hint_for(name: str) -> str:
  n = name.lower()
  for keys, h in GAP_HINTS:
    if any(k in n for k in keys):
      return h
  return "no term of ours computes this: add a term (Playground _spec_term_factories + robots/obs_spec.py TERMS) or `ours: ignore`"


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--in", dest="inp", required=True)
  p.add_argument("--out", required=True)
  p.add_argument("--robot", default=None)
  p.add_argument("--field", action="append", default=[], metavar="terms=KEY")
  p.add_argument("--strict", action="store_true")
  a = p.parse_args(argv)
  try:
    with open(a.inp) as f:
      doc = json.load(f)
  except (OSError, ValueError) as e:
    print(f"error: {e}", file=sys.stderr)
    return 2
  forced = dict(x.split("=", 1) for x in a.field).get("terms")
  kit, src, gaps = build_kit(doc, a.robot, forced)
  mapped, unmapped = classify_terms(kit)
  total = sum(t["dim"] * (1 + int(t.get("history", kit["history"]) or 0)) for t in (kit["observations"] or []))
  if kit["observations"]:
    if kit["obs_dim"] and total != kit["obs_dim"]:
      gaps.append(f"term sizes add up to {total} but obs_dim says {kit['obs_dim']}: history or a missing term?")
    elif not kit["obs_dim"]:
      src.append(f"obs width from terms = {total}")
  for t in unmapped:
    gaps.append(f"term '{t['name']}' (dim {t['dim']}): {hint_for(t['name'])}")

  os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
  header = ("# GENERATED by tools/kit15/interface_to_kit.py from the organizers' interface.json.\n"
            "# READ IT against their documentation before training. Gaps: see the .report.md next to it.\n")
  with open(a.out, "w") as f:
    f.write(header)
    yaml.safe_dump(kit, f, sort_keys=False, default_flow_style=None)
  dry = json.loads(json.dumps(kit))
  for t in dry["observations"] or []:
    if t in unmapped or not (t.get("ours") or obs_spec.ALIASES.get(str(t["name"]).lower())):
      t["ours"] = "ignore"
  with open(a.out + ".dryrun.yaml", "w") as f:
    f.write("# DRY RUN ONLY: unmappable terms set to `ours: ignore`. NEVER train/submit with this file.\n")
    yaml.safe_dump(dry, f, sort_keys=False, default_flow_style=None)

  lines = [f"# interface.json -> kit report\n\nInput: `{a.inp}`  Kit: `{a.out}`\n", "## Read from the file"]
  lines += [f"- {s}" for s in src] or ["- (nothing)"]
  lines += ["", "## Gaps (decide before training)"] + ([f"- {g}" for g in gaps] or ["- none"])
  plan_txt = ""
  rc = 0
  for label, path in (("kit file", a.out), ("dry-run file", a.out + ".dryrun.yaml")):
    try:
      plan = obs_spec.load_plan(path, a.robot)
      plan_txt += f"\n## obs_spec plan on the {label}\n```\n{plan.summary()}\n```\n"
      if label == "kit file":
        break
    except (obs_spec.SpecError, OSError, KeyError, ValueError) as e:
      plan_txt += f"\n## obs_spec plan on the {label}: ERROR\n`{e}`\n"
      rc = 1
  lines.append(plan_txt)
  report = "\n".join(lines)
  with open(a.out + ".report.md", "w") as f:
    f.write(report)
  print(report)
  print(f"\nwrote {a.out}, {a.out}.dryrun.yaml, {a.out}.report.md")
  if gaps and (a.strict or rc):
    return 1
  return 1 if (rc or unmapped) else 0


if __name__ == "__main__":
  sys.exit(main())
