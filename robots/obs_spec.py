"""Organizer observation spec -> training layout + export adapter.

On 15 Dec the organizers fix the policy's input features. This module turns
their spec (ONE YAML file, starter-kit format, see robots/kits/README.md) into
the two things our pipeline needs, so changing the input = editing that file:

  1. the TRAINING layout: which actor terms the Playground env builds, with
     per-term history and clipping. Written as JSON and passed to the env via
     the OBS_SPEC environment variable (Playground branch ness-obsspec,
     tasks/whole_body/tracking/task.py: actor_terms_from_spec).
  2. the EXPORT ADAPTER: an exact affine re-indexing between the kit's vector
     and ours, applied inside the ONNX by tools/onnx_io_adapter.py:

       x_train = x_kit[obs_perm] * obs_mul + obs_add      (input side)
       a_kit   = a_train[act_perm] * act_mul + act_add    (output side)

     It absorbs everything that is a pure re-indexing or a known affine map:
     term order, joint order, per-term scales, frame-major vs term-major
     history stacking, history age order, (x,y,z,w) vs (w,x,y,z) quaternions,
     a different default pose for joint_pos_rel, and a different action
     convention (scale / default offset / absolute targets).

What it can NOT absorb (it says so; you retrain): a term we cannot compute
(add it to the Playground registry or mark it `ours: ignore`), a term we
train on that the kit does not give, a different joint SET (= another robot),
a different control rate.

Our training order is the robot's default actor order for the terms it has,
then extra terms in kit order. So when the kit's term SET (and history) equals
one of our default layouts, existing checkpoints are reused: export-only.

CLI:
  python robots/obs_spec.py plan    --spec robots/kits/x.yaml [--robot g1_23]
  python robots/obs_spec.py compile --spec robots/kits/x.yaml --out run/obs_spec_train.json

Needs pyyaml + numpy only (no simulator, no torch).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from robots import robot_config  # pylint: disable=wrong-import-position

# ---------------------------------------------------------------------------
# Term registry: what our env can produce (must match the Playground's
# _spec_term_factories). size: int or "nj"/"2nj"; joint_blocks: how many
# nj-long per-joint blocks the term is made of (0 = not per joint).
# ---------------------------------------------------------------------------
TERMS: dict[str, dict[str, Any]] = {
    "command": {"size": "2nj", "joint_blocks": 2, "se": False,
                "desc": "ref joint_pos (nj) + ref joint_vel (nj)"},
    "motion_anchor_pos_b": {"size": 3, "joint_blocks": 0, "se": True,
                            "desc": "ref torso pos in robot torso frame"},
    "motion_anchor_ori_b": {"size": 6, "joint_blocks": 0, "se": False,
                            "desc": "ref torso rot in robot torso frame, 6D (2 matrix columns)"},
    "base_lin_vel": {"size": 3, "joint_blocks": 0, "se": True,
                     "desc": "pelvis IMU linear velocity, body frame"},
    "base_ang_vel": {"size": 3, "joint_blocks": 0, "se": False,
                     "desc": "pelvis IMU gyro, body frame"},
    "joint_pos_rel": {"size": "nj", "joint_blocks": 1, "se": False,
                      "desc": "q - default_joint_pos"},
    "joint_vel": {"size": "nj", "joint_blocks": 1, "se": False, "desc": "qdot"},
    "last_action": {"size": "nj", "joint_blocks": 1, "se": False,
                    "desc": "previous policy output"},
    "projected_gravity": {"size": 3, "joint_blocks": 0, "se": False,
                          "desc": "gravity unit vector in pelvis frame"},
    "base_quat": {"size": 4, "joint_blocks": 0, "se": False,
                  "desc": "pelvis orientation in world, (w,x,y,z), w>=0"},
    "ref_joint_pos": {"size": "nj", "joint_blocks": 1, "se": False,
                      "desc": "ref joint positions (absolute)"},
    "ref_joint_vel": {"size": "nj", "joint_blocks": 1, "se": False,
                      "desc": "ref joint velocities"},
    "joint_pos_abs": {"size": "nj", "joint_blocks": 1, "se": False,
                      "desc": "q (absolute)"},
}
IGNORE = "ignore"   # `ours: ignore` = the policy does not read this kit term

# Organizer names we might see -> our term. Extend on the day, or set
# `ours:` on the term in the kit file (wins over this table).
ALIASES: dict[str, str] = {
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
    "joint_vel": "joint_vel", "dof_vel": "joint_vel", "qvel": "joint_vel",
    "joint_vel_rel": "joint_vel",
    "last_action": "last_action", "last_actions": "last_action",
    "prev_action": "last_action", "actions": "last_action", "action": "last_action",
    "projected_gravity": "projected_gravity", "gravity": "projected_gravity",
    "proj_gravity": "projected_gravity", "gravity_b": "projected_gravity",
    "base_quat": "base_quat", "root_quat": "base_quat", "imu_quat": "base_quat",
    "base_orientation": "base_quat",
    "ref_joint_pos": "ref_joint_pos", "motion_joint_pos": "ref_joint_pos",
    "ref_dof_pos": "ref_joint_pos", "target_joint_pos": "ref_joint_pos",
    "ref_joint_vel": "ref_joint_vel", "motion_joint_vel": "ref_joint_vel",
    "ref_dof_vel": "ref_joint_vel",
    "joint_pos_abs": "joint_pos_abs", "qpos": "joint_pos_abs", "dof_pos_abs": "joint_pos_abs",
}


class SpecError(ValueError):
  """The kit spec cannot be served by our env (message says what to do)."""


def term_size(name: str, nj: int) -> int:
  return robot_config.eval_size(str(TERMS[name]["size"]).replace("2nj", "2*nj"), nj)


def _per_elem(value: Any, n: int, what: str, default: float) -> np.ndarray:
  """Scalar or list -> float64 array of length n (None -> default)."""
  if value is None:
    return np.full(n, default, dtype=np.float64)
  if isinstance(value, (int, float)):
    return np.full(n, float(value), dtype=np.float64)
  arr = np.asarray(value, dtype=np.float64).reshape(-1)
  if arr.size != n:
    raise SpecError(f"{what}: {arr.size} values for {n} elements")
  return arr


# ---------------------------------------------------------------------------
# The compiled plan.
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class KitTerm:
  kit_name: str
  ours: str            # our term name or IGNORE
  dim: int             # per frame
  history: int         # past frames; total = dim * (history + 1)
  scale: np.ndarray    # (dim,) kit_value = raw * scale (kit element order)
  clip: tuple[float, float] | None


@dataclasses.dataclass
class Plan:
  robot: str
  spec_path: str
  kit_terms: list[KitTerm]
  train_terms: list[tuple[str, int]]          # (our name, history) in training order
  train_clip: dict[str, tuple[list, list]]    # our name -> (min, max) raw, our elem order
  kit_dim: int
  train_dim: int
  obs_perm: np.ndarray
  obs_mul: np.ndarray
  obs_add: np.ndarray
  act_perm: np.ndarray
  act_mul: np.ndarray
  act_add: np.ndarray
  onnx_input: dict
  onnx_output: dict
  file_name: str
  matches_default: str | None                 # "with_se" / "without_se" / None
  notes: list[str]
  history_layout: str = "term_major"          # kit's, for the printed layout table
  history_order: str = "oldest_first"

  @property
  def retrain_needed(self) -> bool:
    return self.matches_default is None

  def train_json(self, nj: int) -> dict:
    """What the Playground env reads (OBS_SPEC)."""
    terms = []
    for name, hist in self.train_terms:
      lo, hi = self.train_clip.get(name, (None, None))
      terms.append({"name": name, "history": hist, "clip_min": lo, "clip_max": hi})
    return {"version": 1, "num_joints": nj, "source": os.path.abspath(self.spec_path),
            "robot": self.robot, "actor_terms": terms, "train_dim": self.train_dim}

  def adapter_json(self) -> dict:
    return {
        "kit_dim": self.kit_dim, "train_dim": self.train_dim,
        "obs_perm": self.obs_perm.tolist(), "obs_mul": self.obs_mul.tolist(),
        "obs_add": self.obs_add.tolist(), "act_perm": self.act_perm.tolist(),
        "act_mul": self.act_mul.tolist(), "act_add": self.act_add.tolist(),
        "onnx_input": self.onnx_input, "onnx_output": self.onnx_output,
    }

  def apply_obs(self, x_kit: np.ndarray) -> np.ndarray:
    """Reference implementation of the input adapter (numpy, for tests)."""
    return x_kit[..., self.obs_perm] * self.obs_mul + self.obs_add

  def apply_act(self, a_train: np.ndarray) -> np.ndarray:
    return a_train[..., self.act_perm] * self.act_mul + self.act_add

  def summary(self) -> str:
    lines = [f"Obs plan: {self.spec_path} -> robot {self.robot}",
             f"  kit input  {self.kit_dim} floats, {len(self.kit_terms)} term(s):"]
    def sc(t):
      return (f"scale {t.scale[0]:g}" if np.allclose(t.scale, t.scale[0])
              else "scale per-elem")
    hist = self.kit_terms[0].history if self.kit_terms else 0
    if self.history_layout == "frame_major" and hist:
      # Offsets as they really are in the kit vector: whole frames, each frame
      # = all terms once. Printing term blocks here would not match the kit docs.
      fw = sum(t.dim for t in self.kit_terms)
      ages = (list(range(hist + 1)) if self.history_order == "newest_first"
              else list(range(hist, -1, -1)))
      lines.append(f"    frame-major: {hist + 1} frames x {fw} floats, {self.history_order}"
                   f" (frame at [0:{fw}] = age {ages[0]}, age 0 = current)")
      off = 0
      for t in self.kit_terms:
        lines.append(f"    [{off:4d}:{off + t.dim:4d}] +k*{fw:<4d} {t.kit_name:<15} -> {t.ours:<20}"
                     f" dim {t.dim:3d} {sc(t)}" + (f" clip {t.clip}" if t.clip else ""))
        off += t.dim
    else:
      off = 0
      for t in self.kit_terms:
        n = t.dim * (t.history + 1)
        order = f" {self.history_order}" if t.history else ""
        lines.append(f"    [{off:4d}:{off + n:4d}] {t.kit_name:<22} -> {t.ours:<20}"
                     f" dim {t.dim:3d} x{t.history + 1}{order} {sc(t)}"
                     + (f" clip {t.clip}" if t.clip else ""))
        off += n
    lines.append(f"  training   {self.train_dim} floats: "
                 + ", ".join(f"{n}{f'(H{h})' if h else ''}" for n, h in self.train_terms))
    if self.matches_default:
      lines.append(f"  => SAME term set as our default layout ({self.matches_default}):"
                   " existing checkpoints work, EXPORT ONLY (no retrain).")
    else:
      lines.append("  => term set differs from our default layouts: RETRAIN"
                   " (scratch) with KIT_SPEC set.")
    ident_in = (np.array_equal(self.obs_perm, np.arange(self.train_dim))
                and np.allclose(self.obs_mul, 1) and np.allclose(self.obs_add, 0)
                and self.kit_dim == self.train_dim)
    ident_out = (np.array_equal(self.act_perm, np.arange(len(self.act_perm)))
                 and np.allclose(self.act_mul, 1) and np.allclose(self.act_add, 0))
    lines.append(f"  adapter: input {'identity' if ident_in else 'gather+affine'},"
                 f" output {'identity' if ident_out else 'gather+affine'};"
                 f" ONNX {self.onnx_input['name']}{self.onnx_input['shape']} ->"
                 f" {self.onnx_output['name']}{self.onnx_output['shape']},"
                 f" file {self.file_name}")
    for n in self.notes:
      lines.append(f"  NOTE: {n}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Compile.
# ---------------------------------------------------------------------------
def resolve(spec: dict, robot: robot_config.RobotConfig,
            spec_path: str = "<dict>") -> Plan:
  """Compiles a kit spec dict against our robot config. Raises SpecError."""
  nj = robot.nj
  ours_names = robot.joint_names
  notes: list[str] = []

  # --- joints ---------------------------------------------------------------
  kit_joints = spec.get("joint_order") or ours_names
  if sorted(kit_joints) != sorted(ours_names):
    missing = [j for j in kit_joints if j not in ours_names]
    extra = [j for j in ours_names if j not in kit_joints]
    raise SpecError(
        f"joint SET differs from robots/{robot.name}: kit-only {missing}, ours-only"
        f" {extra}. That is a different robot (new robots/<name>.yaml + Playground"
        " variant), not an obs-adapter change. For R1 24 vs 26 see"
        " tools/adapt_onnx_joints.py.")
  if spec.get("num_joints") not in (None, nj):
    raise SpecError(f"num_joints {spec['num_joints']} != {nj}")
  k2o = np.array([ours_names.index(j) for j in kit_joints])   # kit joint -> our idx
  if spec.get("joint_order") and list(kit_joints) != list(ours_names):
    notes.append("joint order differs from ours: permuted in the adapter")

  hz = spec.get("control_hz")
  if hz is not None and abs(float(hz) - robot.control_hz) > 1e-6:
    raise SpecError(f"control_hz {hz} != ours {robot.control_hz}: change the task's"
                    " _CONTROL_TIMESTEP and retrain (not an adapter job)")

  our_def = np.asarray(robot.default_joint_pos, dtype=np.float64)
  our_scale = np.asarray(robot.action_scale, dtype=np.float64)
  # kit per-joint values come in kit joint order -> convert to OUR order
  def to_ours(v_kit: np.ndarray) -> np.ndarray:
    out = np.empty(nj)
    out[k2o] = v_kit
    return out
  kit_def = (to_ours(_per_elem(spec["default_joint_pos"], nj, "default_joint_pos", 0))
             if spec.get("default_joint_pos") is not None else our_def.copy())

  act = spec.get("action") or {}
  atype = act.get("type") or "joint_position_offset"
  if atype not in ("joint_position_offset", "joint_position_absolute"):
    raise SpecError(f"action.type {atype}: only joint position targets are supported"
                    " (torque output needs a different task)")
  if act.get("dim") not in (None, nj):
    raise SpecError(f"action.dim {act['dim']} != {nj}")
  kit_ascale = (to_ours(_per_elem(act.get("scale"), nj, "action.scale", 1))
                if act.get("scale") is not None else our_scale.copy())
  if np.any(kit_ascale <= 0):
    raise SpecError("action.scale must be > 0")

  # --- kit terms ------------------------------------------------------------
  layout = spec.get("history_layout") or "term_major"
  order = spec.get("history_order") or "oldest_first"
  if layout not in ("term_major", "frame_major"):
    raise SpecError(f"history_layout {layout}: use term_major or frame_major")
  if order not in ("oldest_first", "newest_first"):
    raise SpecError(f"history_order {order}: use oldest_first or newest_first")
  default_hist = int(spec.get("history") or 0)

  obs = spec.get("observations")
  if not obs:
    raise SpecError("observations: list is empty / not given; fill in the kit's terms")
  kit_terms: list[KitTerm] = []
  for o in obs:
    kname = o["name"]
    ours = o.get("ours") or ALIASES.get(kname)
    if ours is None:
      raise SpecError(
          f"kit term '{kname}' unknown. Set `ours:` to one of {sorted(TERMS)} or"
          f" `ours: ignore` (policy does not read it). A genuinely new quantity"
          " needs a Playground term + retrain.")
    if ours != IGNORE and ours not in TERMS:
      raise SpecError(f"kit term '{kname}': ours={ours} is not a known term")
    dim = int(o["dim"])
    if ours != IGNORE and term_size(ours, nj) != dim:
      raise SpecError(f"kit term '{kname}' -> {ours}: dim {dim}, ours is"
                      f" {term_size(ours, nj)} per frame")
    hist = int(o.get("history", default_hist) or 0)
    scale = _per_elem(o.get("scale"), dim, f"{kname}.scale", 1.0)
    if np.any(scale == 0):
      raise SpecError(f"{kname}: scale 0 makes the term unusable; mark it ours: ignore")
    clip = tuple(o["clip"]) if o.get("clip") is not None else None
    kit_terms.append(KitTerm(kname, ours, dim, hist, scale, clip))
  used = [t for t in kit_terms if t.ours != IGNORE]
  seen: dict[str, str] = {}
  for t in used:
    if t.ours in seen:
      raise SpecError(f"kit terms '{seen[t.ours]}' and '{t.kit_name}' both map to"
                      f" {t.ours}; set `ours:` on one of them (or ignore)")
    seen[t.ours] = t.kit_name
  if layout == "frame_major" and len({t.history for t in kit_terms}) > 1:
    raise SpecError("frame_major history needs the same history on every term")
  ign = [t.kit_name for t in kit_terms if t.ours == IGNORE]
  if ign:
    notes.append(f"ignored kit terms (policy never reads them): {ign}")
  if order == "newest_first" or layout == "frame_major":
    if any(t.history for t in kit_terms):
      notes.append(f"history {layout}/{order}: re-stacked in the adapter"
                   " (training is term-major, oldest first)")
  if any(t.history for t in used):
    notes.append("history at episode start: our env fills all frames with the first"
                 " observation; confirm the kit does the same (vs zeros)")

  # --- training layout ------------------------------------------------------
  # Kits that split `command` into ref_joint_pos + ref_joint_vel give the SAME
  # 2nj numbers. When training them as our `command` (first / second joint
  # block) makes the term set equal a default layout, do that: default-layout
  # checkpoints then work, EXPORT ONLY instead of a 50-min retrain (fake kit
  # V1, 11 Dec). Retrain-path kits keep the separate terms, so layouts that
  # kit-trained checkpoints already use (rehearsal B/C, 11 Dec night) never
  # change under them. No merge with a clip (train_clip is per term).
  split = {"ref_joint_pos": 0, "ref_joint_vel": 1}
  halves = [t for t in used if t.ours in split]
  can_merge = (len(halves) == 2 and "command" not in seen
               and halves[0].history == halves[1].history == 0
               and not any(t.clip for t in halves))
  default_order = [n for n, _ in robot.actor_obs_layout(True)]

  def train_layout(merge: bool):
    tt = lambda t: "command" if merge and t.ours in split else t.ours
    by: dict[str, KitTerm] = {}
    for t in used:
      by.setdefault(tt(t), t)
    names = list(dict.fromkeys(tt(t) for t in used))
    seq = [n for n in default_order if n in by] + [n for n in names if n not in default_order]
    terms = [(n, by[n].history) for n in seq]
    match = None
    for key, se in (("with_se", True), ("without_se", False)):
      if terms == [(n, 0) for n, _ in robot.actor_obs_layout(se)]:
        match = key
    return terms, match

  train_terms, matches = train_layout(False)
  merge_cmd = False
  if can_merge and matches is None:
    m_terms, m_match = train_layout(True)
    if m_match is not None:
      train_terms, matches, merge_cmd = m_terms, m_match, True
      notes.append("kit ref_joint_pos + ref_joint_vel = our `command` (2 joint blocks):"
                   " exported as command")

  def train_term(t: KitTerm) -> str:
    return "command" if merge_cmd and t.ours in split else t.ours

  def block_off(t: KitTerm) -> int:
    return split[t.ours] * nj if merge_cmd and t.ours in split else 0
  if matches is None:
    if any(t.ours in ("motion_anchor_pos_b", "base_lin_vel") for t in used):
      notes.append("kit gives motion_anchor_pos_b/base_lin_vel: a real robot needs a"
                   " state estimator for them")

  # train index of every (term, age, our element)
  train_index: dict[tuple[str, int, int], int] = {}
  off = 0
  for name, hist in train_terms:
    n = term_size(name, nj)
    for pos in range(hist + 1):          # reaf: oldest .. newest
      age = hist - pos
      for e in range(n):
        train_index[(name, age, e)] = off
        off += 1
  train_dim = off

  # kit element e (kit order) of a term -> our element index
  def our_elem(t: KitTerm, e: int) -> int:
    blocks = TERMS[t.ours]["joint_blocks"]
    if blocks:
      b, j = divmod(e, nj)
      return b * nj + int(k2o[j])
    if t.ours == "base_quat":
      qo = None
      for o in obs:
        if o["name"] == t.kit_name:
          qo = o.get("quat_order", "wxyz")
      if qo not in ("wxyz", "xyzw"):
        raise SpecError(f"{t.kit_name}: quat_order must be wxyz or xyzw")
      return [1, 2, 3, 0][e] if qo == "xyzw" else e
    return e

  # kit vector positions -> (term, age, kit element)
  kit_seq: list[tuple[KitTerm, int, int]] = []
  def ages(h: int) -> list[int]:
    return list(range(h, -1, -1)) if order == "oldest_first" else list(range(h + 1))
  if layout == "term_major":
    for t in kit_terms:
      for age in ages(t.history):
        kit_seq.extend((t, age, e) for e in range(t.dim))
  else:
    for age in ages(kit_terms[0].history):
      for t in kit_terms:
        kit_seq.extend((t, age, e) for e in range(t.dim))
  kit_dim = len(kit_seq)

  # affine per our element of a term: raw = kit_val * mul + add
  def affine(t: KitTerm) -> tuple[np.ndarray, np.ndarray]:
    n = t.dim
    mul_k = 1.0 / t.scale                      # kit elem order
    add_o = np.zeros(term_size(t.ours, nj))    # our elem order
    mul_o = np.empty(n)
    for e in range(n):
      mul_o[our_elem(t, e)] = mul_k[e]
    if t.ours == "joint_pos_rel":
      add_o += kit_def - our_def               # kit: q - kit_def ; ours: q - our_def
    elif t.ours == "last_action":
      # kit action a_k -> q = (kit_def or 0) + kit_ascale * a_k ; ours a_o = (q - our_def)/our_scale
      # (absolute targets: q = a_k, i.e. default 0 and scale 1)
      offset_type = atype == "joint_position_offset"
      base = kit_def if offset_type else np.zeros(nj)
      k_scale = kit_ascale if offset_type else np.ones(nj)
      mul_o *= k_scale / our_scale
      add_o += (base - our_def) / our_scale
    return mul_o, add_o

  aff = {t.ours: affine(t) for t in used}
  obs_perm = np.full(train_dim, -1, dtype=np.int64)
  obs_mul = np.ones(train_dim)
  obs_add = np.zeros(train_dim)
  for kpos, (t, age, e) in enumerate(kit_seq):
    if t.ours == IGNORE:
      continue
    oe = our_elem(t, e)
    ti = train_index[(train_term(t), age, oe + block_off(t))]
    if obs_perm[ti] != -1:
      raise SpecError(f"internal: train element {ti} mapped twice")
    obs_perm[ti] = kpos
    obs_mul[ti], obs_add[ti] = aff[t.ours][0][oe], aff[t.ours][1][oe]
  if (obs_perm < 0).any():
    raise SpecError("internal: some training inputs have no kit source")

  # clip in raw units (our element order), applied by the env. The kit gives
  # its bounds in KIT element order (scalar or one value per element; null =
  # open side): they must be permuted like the values (joint order, quat
  # order) before the affine map, or each joint gets another joint's bounds.
  train_clip: dict[str, tuple[list, list]] = {}
  for t in used:
    if t.clip:
      if len(t.clip) != 2:
        raise SpecError(f"{t.kit_name}.clip: give [min, max], got {list(t.clip)}")
      mul_o, add_o = aff[t.ours]
      bounds = []
      for side, inf in ((t.clip[0], -np.inf), (t.clip[1], np.inf)):
        k = _per_elem(side, t.dim, f"{t.kit_name}.clip", inf)
        o = np.empty(t.dim)
        for e in range(t.dim):
          o[our_elem(t, e)] = k[e]
        with np.errstate(invalid="ignore"):
          bounds.append(o * mul_o + add_o)
      a, b = bounds
      lo, hi = np.fmin(a, b), np.fmax(a, b)   # a negative scale swaps the sides
      lo = np.where(np.isfinite(lo), lo, -1e30)
      hi = np.where(np.isfinite(hi), hi, 1e30)
      train_clip[t.ours] = (lo.tolist(), hi.tolist())
  if matches is not None and train_clip:
    notes.append(f"kit clips {sorted(train_clip)}: an existing checkpoint was"
                 " trained WITHOUT that clip. Export-only still works, but the"
                 " policy sees clipped values it never saw; retrain if the clip"
                 " is hit often")

  # output: kit joint j <- our joint k2o[j]
  act_perm = k2o.astype(np.int64)
  if atype == "joint_position_offset":
    # q = our_def + our_scale a_o = kit_def + kit_ascale a_k
    act_mul = (our_scale / kit_ascale)[k2o]
    act_add = ((our_def - kit_def) / kit_ascale)[k2o]
  else:
    act_mul = our_scale[k2o]
    act_add = our_def[k2o]
    notes.append("action is ABSOLUTE joint targets: adapter outputs default + scale * a")

  # ONNX signature
  onnx_sec = spec.get("onnx") or {}
  ins, outs = onnx_sec.get("inputs") or [], onnx_sec.get("outputs") or []
  if len(ins) > 1 or len(outs) > 1:
    raise SpecError("multi-tensor ONNX signatures are not supported by the adapter")
  oin = dict(ins[0]) if ins else {"name": "obs", "dtype": "float32", "shape": [1, kit_dim]}
  oout = dict(outs[0]) if outs else {"name": "actions", "dtype": "float32", "shape": [1, nj]}
  for io, want, what in ((oin, kit_dim, "input"), (oout, nj, "output")):
    io.setdefault("dtype", "float32")
    if io.get("dtype") != "float32":
      raise SpecError(f"onnx {what} dtype {io['dtype']}: only float32 supported")
    shp = io.get("shape") or [1, want]
    last = shp[-1]
    if isinstance(last, int) and last != want:
      raise SpecError(f"onnx {what} width {last} but the observation list adds up to"
                      f" {want}" if what == "input" else f"onnx output width {last} != {want}")
    io["shape"] = shp
  if spec.get("obs_dim") not in (None, kit_dim):
    raise SpecError(f"obs_dim {spec['obs_dim']} != sum of observation terms {kit_dim}")

  return Plan(robot.name, spec_path, kit_terms, train_terms, train_clip, kit_dim,
              train_dim, obs_perm, obs_mul, obs_add, act_perm, act_mul, act_add,
              oin, oout, onnx_sec.get("file_name") or "policy.onnx", matches, notes,
              layout, order)


def robot_for_spec(spec: dict, robot: str | None) -> robot_config.RobotConfig:
  """--robot wins, then the kit's `our_robot:` key, then $ROBOT."""
  return robot_config.load(robot or spec.get("our_robot"))


def load_plan(spec_path: str, robot: str | None = None) -> Plan:
  spec = robot_config._read_structured(spec_path) or {}  # pylint: disable=protected-access
  return resolve(spec, robot_for_spec(spec, robot), spec_path)


def training_signature(train_json: str | None, robot: robot_config.RobotConfig) -> tuple:
  """What a checkpoint's actor input means: "DEFAULT" (no OBS_SPEC, or a
  compiled spec equal to our with_se layout) or the compiled term list."""
  if not train_json or not os.path.exists(train_json):
    return ("DEFAULT",)
  with open(train_json) as f:
    terms = json.load(f)["actor_terms"]
  sig = tuple((t["name"], int(t.get("history") or 0),
               json.dumps(t.get("clip_min")), json.dumps(t.get("clip_max"))) for t in terms)
  default = tuple((n, 0, "null", "null") for n, _ in robot.actor_obs_layout(True))
  return ("DEFAULT",) if sig == default else sig


def warm_start_check(init_ckpt: str, train_json: str | None,
                     robot: robot_config.RobotConfig) -> str | None:
  """None if init_ckpt was trained with the same actor input meaning as this
  run (train_json = this run's compiled OBS_SPEC or None), else the reason.

  Catches the silent case: two layouts of the SAME width (e.g. gravity in
  place of lin vel) load without a shape error and train on wrong semantics.
  """
  init_run = os.path.dirname(os.path.dirname(os.path.abspath(init_ckpt)))
  init_json = os.path.join(init_run, "obs_spec_train.json")
  a = training_signature(init_json, robot)
  b = training_signature(train_json, robot)
  if a == b:
    return None
  def show(sig):
    return "default layout" if sig == ("DEFAULT",) else ", ".join(
        f"{n}{f'(H{h})' if h else ''}" for n, h, _, _ in sig)
  return (f"checkpoint {init_ckpt} was trained on [{show(a)}], this run trains on"
          f" [{show(b)}]. Warm start only from a run with the SAME KIT_SPEC"
          f" (or none on both sides).")


def main(argv: list[str] | None = None) -> int:
  argv = sys.argv[1:] if argv is None else argv
  if argv and argv[0] == "warmcheck":
    # obs_spec.py warmcheck <init_ckpt> <this run's obs_spec_train.json or ''> <robot>
    reason = warm_start_check(argv[1], argv[2] or None, robot_config.load(argv[3]))
    if reason:
      print(f"!! {reason}", file=sys.stderr)
      return 3
    return 0
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("cmd", choices=["plan", "compile"])
  p.add_argument("--spec", required=True, help="kit YAML/JSON")
  p.add_argument("--robot", default=None,
                 help="robots/<name>.yaml (default: kit's our_robot, then $ROBOT)")
  p.add_argument("--out", default=None, help="compile: training JSON for OBS_SPEC")
  p.add_argument("--adapter_out", default=None, help="also write the adapter JSON")
  args = p.parse_args(argv)
  try:
    spec = robot_config._read_structured(args.spec) or {}  # pylint: disable=protected-access
    robot = robot_for_spec(spec, args.robot)
    plan = resolve(spec, robot, args.spec)
  except (SpecError, OSError, KeyError) as e:
    print(f"error: {e}", file=sys.stderr)
    return 2
  print(plan.summary())
  if args.cmd == "compile":
    if not args.out:
      print("error: compile needs --out", file=sys.stderr)
      return 2
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
      json.dump(plan.train_json(robot.nj), f, indent=1)
    print(f"wrote {args.out}  (export OBS_SPEC={os.path.abspath(args.out)})")
  if args.adapter_out:
    with open(args.adapter_out, "w") as f:
      json.dump(plan.adapter_json(), f)
  return 0


if __name__ == "__main__":
  sys.exit(main())
