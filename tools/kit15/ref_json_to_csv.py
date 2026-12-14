"""Organizer reference JSON (reference-R1.json / reference-R2.json) -> our motion CSV.

The real file format is NOT known before the 15 Dec handover. This converter
therefore GUESSES the layout from the content, prints every guess it made, and
lets you override each one with a flag the moment you have read the real file.

  python tools/kit15/ref_json_to_csv.py --in reference-R1.json --out runs/r1/ref.csv \
      --robot g1_23 [--inspect] [--strict] [--fps 30] [--angle_unit deg] \
      [--quat_order wxyz] [--up_axis y] [--field joint_pos=dof_positions ...]

Output CSV = the layout `pipeline/prep_motion.py` reads (no header):
  cols 0:3 root position (m, z up), 3:7 root quaternion **xyzw**, 7: joints (rad,
  robots/<robot>.yaml `joint_names` order). Next step (printed at the end):
  `pipeline/prep_motion.py --input_csv ... --input_fps <fps>`.

Layouts understood (see tools/kit15/test_kit15.py for one example of each):
  A. list of frame dicts   {"frames": [{"t":0, "root_pos":[..], "root_quat":[..], "joint_pos":{name:val}|[..]}, ...]}
  B. columns               {"fps":30, "joint_names":[..], "joint_pos":[[T x J]], "root_pos":[[T x 3]], "root_quat":[[T x 4]]}
  C. flat rows             {"frames": [[x,y,z, qx,qy,qz,qw, j0..jN], ...]}  (qpos-like; `--flat_layout`)
  D. joint list per frame  {"joints": [{"name":..,"position":..}, ...]}
Names are matched after normalising (case, `_joint` suffix, separators), so
`left_hip_pitch`, `LeftHipPitch`, `left_hip_pitch_joint` all match.

What it checks (prints WARN, or exits 2 with --strict): non-finite values,
quaternion norm, unit guesses (deg/rad, mm/cm/m), up axis, fps source and
timestamp jitter, joints in the file that our robot lacks (dropped) and joints
our robot has that the file lacks (filled with the default pose), root pose
fabricated when the file has none. Needs numpy only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from robots import robot_config  # pylint: disable=wrong-import-position

# Candidate field names, most specific first. A `--field role=name` always wins.
ALIASES: dict[str, list[str]] = {
    "frames": ["frames", "motion", "data", "poses", "trajectory", "reference", "samples",
               "states", "sequence", "keyframes", "steps"],
    "joint_pos": ["joint_pos", "joint_positions", "joint_angles", "dof_pos", "dof_positions",
                  "qpos_joints", "joints", "angles", "positions", "q", "pos_joint", "dof"],
    "joint_names": ["joint_names", "dof_names", "joint_order", "joint_list", "names",
                    "actuated_joints", "columns"],
    "root_pos": ["root_pos", "root_position", "base_pos", "base_position", "pelvis_pos",
                 "pelvis_position", "root_trans", "root_translation", "trans", "translation",
                 "position", "root_xyz"],
    "root_quat": ["root_quat", "root_rot", "root_rotation", "root_orientation", "base_quat",
                  "base_orientation", "pelvis_quat", "pelvis_orientation", "quat",
                  "orientation", "rotation", "root_quaternion", "quaternion"],
    "root": ["root", "root_pose", "base", "base_pose", "pelvis", "pelvis_pose"],
    "time": ["t", "time", "timestamp", "timestamps", "times", "ts", "time_s"],
    "fps": ["fps", "frame_rate", "framerate", "frequency", "sample_rate", "rate_hz", "hz",
            "control_hz", "sampling_rate"],
    "dt": ["dt", "frame_dt", "frame_time", "timestep", "time_step", "delta_t"],
}
UNIT_KEYS = ["angle_unit", "angle_units", "angles_unit", "joint_unit", "units", "unit"]
QUAT_KEYS = ["quat_order", "quaternion_order", "quat_format", "quaternion_format", "rotation_order"]
G1_29_KEY = "g1_29"


class ConvertError(ValueError):
  """Input cannot be converted; the message says what to pass."""


class Log:
  """Collects what we assumed, printed at the end and saved next to the CSV."""

  def __init__(self):
    self.assumed: list[str] = []
    self.warns: list[str] = []
    self.facts: dict = {}

  def assume(self, msg: str):
    self.assumed.append(msg)

  def warn(self, msg: str):
    self.warns.append(msg)


def _norm_name(s: str) -> str:
  s = re.sub(r"[^a-z0-9]", "", str(s).lower())
  return s[:-5] if s.endswith("joint") and len(s) > 5 else s


def _pick(d: dict, role: str, overrides: dict[str, str]) -> str | None:
  """First key of d matching the role (override first, then ALIASES, case-insensitive)."""
  low = {k.lower(): k for k in d}
  if role in overrides:
    k = overrides[role]
    if k in d:
      return k
    if k.lower() in low:
      return low[k.lower()]
    raise ConvertError(f"--field {role}={k}: no such key. Keys here: {sorted(d)[:30]}")
  for c in ALIASES[role]:
    if c in d:
      return c
    if c in low:
      return low[c]
  return None


def _is_num_list(v) -> bool:
  return isinstance(v, list) and len(v) > 0 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)


def _find_frames(doc, overrides: dict[str, str], log: Log):
  """Returns (container dict with metadata, frames list or None)."""
  if isinstance(doc, list):
    log.assume("top level is a list: treated as the frame list")
    return {}, doc
  if not isinstance(doc, dict):
    raise ConvertError(f"top level is {type(doc).__name__}, expected an object or a list")
  k = _pick(doc, "frames", overrides)
  if k and isinstance(doc[k], list) and doc[k] and not _is_num_list(doc[k]):
    log.assume(f"frames are under key '{k}' ({len(doc[k])} entries)")
    return doc, doc[k]
  if k and isinstance(doc[k], dict):
    # nested: {"motion": {"fps":.., "joint_pos": [...]}} -> recurse once
    log.assume(f"container key '{k}' is an object: looking inside it")
    inner_meta, frames = _find_frames(doc[k], overrides, log)
    return {**doc, **{kk: vv for kk, vv in inner_meta.items()}}, frames
  return doc, None   # column layout (B) or unknown


def _as_array(v, what: str) -> np.ndarray:
  try:
    a = np.asarray(v, dtype=np.float64)
  except (TypeError, ValueError) as e:
    raise ConvertError(f"{what}: not numeric ({e})") from e
  return a


def _rows_from_frames(frames: list, meta: dict, overrides: dict, flat_layout: str, log: Log):
  """Frame list -> dict(joint_pos, names, root_pos, root_quat, time) of per-frame data."""
  n = len(frames)
  first = frames[0]
  names: list[str] | None = None
  jp, rp, rq, tt = [], [], [], []
  if _is_num_list(first):                       # layout C: flat numeric rows
    width = len(first)
    if any(len(f) != width for f in frames):
      raise ConvertError("flat rows have different lengths")
    arr = _as_array(frames, "frames")
    if flat_layout == "auto":
      flat_layout = "root7+joints" if width > 7 else "joints"
      log.assume(f"flat rows of width {width}: assumed layout '{flat_layout}' (override: --flat_layout)")
    if flat_layout == "root7+joints":
      rp, rq, jp = arr[:, 0:3], arr[:, 3:7], arr[:, 7:]
    elif flat_layout == "time+root7+joints":
      tt, rp, rq, jp = arr[:, 0], arr[:, 1:4], arr[:, 4:8], arr[:, 8:]
    elif flat_layout == "joints":
      jp = arr
    else:
      raise ConvertError(f"--flat_layout {flat_layout}: use root7+joints | time+root7+joints | joints")
    return dict(joint_pos=np.asarray(jp), names=None, root_pos=np.asarray(rp) if len(rp) else None,
                root_quat=np.asarray(rq) if len(rq) else None, time=np.asarray(tt) if len(tt) else None)
  if not isinstance(first, dict):
    raise ConvertError(f"frame entries are {type(first).__name__}; expected objects or number lists")
  kj = _pick(first, "joint_pos", overrides)
  if kj is None:
    raise ConvertError(f"no joint field in a frame. Keys: {sorted(first)}. Pass --field joint_pos=<key>")
  kp, kq, kr, kt = (_pick(first, r, overrides) for r in ("root_pos", "root_quat", "root", "time"))
  log.assume(f"per-frame fields: joints='{kj}' root_pos='{kp}' root_quat='{kq}' root='{kr}' time='{kt}'")
  for i, f in enumerate(frames):
    j = f[kj]
    if isinstance(j, dict):                      # {name: value}
      if names is None:
        names = list(j.keys())
      if list(j.keys()) != names:
        j = {k: j[k] for k in names if k in j}
        if len(j) != len(names):
          raise ConvertError(f"frame {i}: joint names differ from frame 0")
      jp.append([j[k] for k in names])
    elif isinstance(j, list) and j and isinstance(j[0], dict):   # layout D
      nk = next((k for k in ("name", "joint", "id") if k in j[0]), None)
      vk = next((k for k in ("position", "pos", "angle", "value", "q") if k in j[0]), None)
      if nk is None or vk is None:
        raise ConvertError(f"joint objects have keys {sorted(j[0])}: need name + position")
      if names is None:
        names = [x[nk] for x in j]
      byname = {x[nk]: x[vk] for x in j}
      jp.append([byname[k] for k in names])
    else:
      jp.append(j)
    if kp:
      rp.append(f[kp])
    if kq:
      rq.append(f[kq])
    if kr and not kp and not kq:                 # packed root
      r = f[kr]
      if isinstance(r, dict):
        pk = _pick(r, "root_pos", overrides)
        qk = _pick(r, "root_quat", overrides)
        rp.append(r[pk]); rq.append(r[qk])
      elif _is_num_list(r) and len(r) == 7:
        rp.append(r[:3]); rq.append(r[3:])
        if i == 0:
          log.assume("packed root has 7 numbers: pos(3) + quat(4)")
      else:
        raise ConvertError(f"root field '{kr}' unreadable: {str(r)[:80]}")
    if kt:
      tt.append(f[kt])
  if names is None:
    nk = _pick(meta, "joint_names", overrides)
    if nk and isinstance(meta[nk], list) and all(isinstance(x, str) for x in meta[nk]):
      names = list(meta[nk])
  return dict(joint_pos=_as_array(jp, "joint_pos"), names=names,
              root_pos=_as_array(rp, "root_pos") if rp else None,
              root_quat=_as_array(rq, "root_quat") if rq else None,
              time=_as_array(tt, "time") if tt else None)


def _rows_from_columns(doc: dict, overrides: dict, log: Log):
  kj = _pick(doc, "joint_pos", overrides)
  if kj is None or not isinstance(doc[kj], list):
    raise ConvertError("neither a frame list nor a joint array found. Top-level keys: "
                       f"{sorted(doc)[:30]}. Use --inspect, then --field joint_pos=<key>")
  kp, kq, kt, kn = (_pick(doc, r, overrides) for r in ("root_pos", "root_quat", "time", "joint_names"))
  log.assume(f"column layout: joints='{kj}' root_pos='{kp}' root_quat='{kq}' time='{kt}' names='{kn}'")
  names = doc[kn] if kn and isinstance(doc[kn], list) and all(isinstance(x, str) for x in doc[kn]) else None
  return dict(joint_pos=_as_array(doc[kj], "joint_pos"), names=names,
              root_pos=_as_array(doc[kp], "root_pos") if kp else None,
              root_quat=_as_array(doc[kq], "root_quat") if kq else None,
              time=_as_array(doc[kt], "time") if kt and isinstance(doc[kt], list) else None)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """Hamilton product, both (..,4) wxyz."""
  aw, ax, ay, az = np.moveaxis(a, -1, 0)
  bw, bx, by, bz = np.moveaxis(b, -1, 0)
  return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                   aw * bx + ax * bw + ay * bz - az * by,
                   aw * by - ax * bz + ay * bw + az * bx,
                   aw * bz + ax * by - ay * bx + az * bw], -1)


def convert(doc, robot_name: str, *, overrides: dict[str, str] | None = None, fps: float | None = None,
            angle_unit: str = "auto", pos_unit: str = "auto", quat_order: str = "auto",
            up_axis: str = "auto", flat_layout: str = "auto", fill_missing: bool = True,
            default_fps: float = 30.0) -> tuple[np.ndarray, float, Log]:
  """Returns (csv array [T, 7+nj], fps, log). Raises ConvertError."""
  overrides = overrides or {}
  log = Log()
  robot = robot_config.load(robot_name)
  nj = robot.nj

  meta, frames = _find_frames(doc, overrides, log)
  d = (_rows_from_frames(frames, meta, overrides, flat_layout, log) if frames
       else _rows_from_columns(meta if isinstance(meta, dict) and meta else doc, overrides, log))
  jp = d["joint_pos"]
  if jp.ndim != 2 or jp.shape[0] < 2:
    raise ConvertError(f"joint array has shape {jp.shape}, need [T>=2, J]")
  T, J = jp.shape
  log.facts.update(frames=T, joints_in_file=J)
  if not np.isfinite(jp).all():
    raise ConvertError("non-finite values in joint data")

  # --- joint names -> our order -------------------------------------------------
  names = d["names"]
  if names is None and isinstance(meta, dict):
    nk = _pick(meta, "joint_names", overrides)
    if nk and isinstance(meta[nk], list) and all(isinstance(x, str) for x in meta[nk]):
      names = list(meta[nk])
  ours = list(robot.joint_names)
  if names is None:
    if J == nj:
      names = ours
      log.warn(f"NO JOINT NAMES in the file; {J} columns == our {nj}: assumed OUR order ({robot_name}). "
               "Verify against the organizers' joint list before training!")
    elif J == 29 and robot_name != G1_29_KEY:
      names = list(robot_config.load(G1_29_KEY).joint_names)
      log.warn("NO JOINT NAMES; 29 columns: assumed g1_29 (Unitree G1 29-DoF) order and dropped the "
               "joints our robot lacks. Verify!")
    else:
      raise ConvertError(f"{J} joint columns, no names, and our {robot_name} has {nj}: pass names in "
                         "the file or --joint_names a,b,c")
  if len(names) != J:
    raise ConvertError(f"{len(names)} joint names but {J} joint columns")
  idx_of = {_norm_name(n): i for i, n in enumerate(names)}
  if len(idx_of) != len(names):
    raise ConvertError("joint names collide after normalisation (e.g. left/right dropped?)")
  default = np.asarray(robot.default_joint_pos, dtype=np.float64)
  src_idx = {n: idx_of.get(_norm_name(n)) for n in ours}
  missing = [n for n, i in src_idx.items() if i is None]
  used = {i for i in src_idx.values() if i is not None}
  dropped = [names[i] for i in range(J) if i not in used]
  if missing:
    msg = f"joints our robot has but the file lacks (held at default pose): {missing}"
    if not fill_missing:
      raise ConvertError(msg)
    log.warn(msg)
  if dropped:
    log.warn(f"joints in the file our robot lacks (DROPPED): {dropped}")
  log.facts.update(joints_missing=missing, joints_dropped=dropped)
  if not used:
    raise ConvertError(f"no joint name matched our {robot_name} joints. File names: {names[:8]}...")

  # --- angle unit (decided on the joints we use, before the default-fill) -------
  hint = None
  for src in (meta if isinstance(meta, dict) else {}, doc if isinstance(doc, dict) else {}):
    for k in UNIT_KEYS:
      if isinstance(src.get(k), str):
        s_ = src[k].lower()
        hint = "deg" if s_.startswith("deg") else "rad" if s_.startswith("rad") else hint
    if hint:
      break
  peak = float(np.abs(jp[:, sorted(used)]).max())
  if angle_unit == "auto":
    if hint:
      angle_unit = hint
      log.assume(f"angle unit '{hint}' (from the file's own unit key)")
    elif peak > 7.0:
      angle_unit = "deg"
      log.assume(f"angle unit deg (peak |angle| {peak:.1f} > 7: cannot be radians)")
    else:
      angle_unit = "rad"
      log.assume(f"angle unit rad (peak |angle| {peak:.2f} <= 7). A deg file with tiny motion would also "
                 "look like this: check the replay!")
  if angle_unit == "deg":
    jp = np.deg2rad(jp)
  log.facts["angle_unit"] = angle_unit
  out_j = np.tile(default, (T, 1))
  for k, n in enumerate(ours):
    if src_idx[n] is not None:
      out_j[:, k] = jp[:, src_idx[n]]

  # --- root pose ----------------------------------------------------------------
  pos, quat = d["root_pos"], d["root_quat"]
  fabricated = []
  if pos is None:
    fabricated.append("position")
    pos = np.tile(np.array([0.0, 0.0, 0.79]), (T, 1))
  if quat is None:
    fabricated.append("orientation")
    quat = np.tile(np.array([1.0, 0, 0, 0]), (T, 1))
    quat_order = "wxyz"
  if fabricated:
    log.warn(f"ROOT {' + '.join(fabricated)} NOT IN THE FILE: fabricated (stand at 0.79 m / identity). Tracking "
             "uses joints only; global root terms in the policy input will be wrong. Ask the organizers.")
  pos, quat = pos.astype(np.float64), quat.astype(np.float64)
  if pos.shape != (T, 3) or quat.shape != (T, 4):
    raise ConvertError(f"root shapes pos {pos.shape} quat {quat.shape}, expected ({T},3) and ({T},4)")
  if not (np.isfinite(pos).all() and np.isfinite(quat).all()):
    raise ConvertError("non-finite root values")

  if pos_unit == "auto":
    big = max(float(np.median(pos[:, 2])), float(np.median(pos[:, 1])))
    pos_unit = "mm" if big > 200 else "cm" if big > 8 else "m"
    if not fabricated:
      log.assume(f"position unit {pos_unit} (median height-like value {big:.2f})")
  scale = {"m": 1.0, "cm": 0.01, "mm": 0.001}[pos_unit]
  if not fabricated:
    pos = pos * scale

  if up_axis == "auto":
    zmed, ymed = float(np.median(pos[:, 2])), float(np.median(pos[:, 1]))
    up_axis = "y" if (not fabricated and 0.45 < ymed < 1.3 and abs(zmed) < 0.3) else "z"
    if not fabricated:
      log.assume(f"up axis {up_axis} (median y={ymed:.2f}, z={zmed:.2f}); override --up_axis")
  if quat_order == "auto":
    # the largest component of an upright root quaternion is w. Compare columns 0 and 3.
    m0, m3 = float(np.abs(quat[:, 0]).mean()), float(np.abs(quat[:, 3]).mean())
    quat_order = "wxyz" if m0 >= m3 else "xyzw"
    if abs(m0 - m3) < 0.3:
      log.warn(f"quaternion order ambiguous (|col0|={m0:.2f}, |col3|={m3:.2f}) -> guessed {quat_order}. "
               "Set --quat_order explicitly after reading the real file!")
    else:
      log.assume(f"quaternion order {quat_order} (|col0|={m0:.2f}, |col3|={m3:.2f}; w is the large one)")
  q = quat if quat_order == "wxyz" else quat[:, [3, 0, 1, 2]]       # to wxyz internally
  nrm = np.linalg.norm(q, axis=1)
  if nrm.min() < 1e-6:
    raise ConvertError("zero-length quaternion in the file")
  if abs(nrm - 1).max() > 1e-2:
    log.warn(f"quaternion norm off by up to {abs(nrm - 1).max():.3f}: renormalised")
  q = q / nrm[:, None]
  if up_axis == "y":
    # Y-up -> Z-up: rotate the world by +90 deg about x. (x,y,z) -> (x,-z,y)
    pos = np.stack([pos[:, 0], -pos[:, 2], pos[:, 1]], 1)
    s = math.sqrt(0.5)
    q = _quat_mul(np.tile(np.array([s, s, 0, 0]), (T, 1)), q)
  # keep the sign continuous, w >= 0 at frame 0
  for i in range(1, T):
    if float(q[i] @ q[i - 1]) < 0:
      q[i] = -q[i]
  if q[0, 0] < 0:
    q = -q
  q_xyzw = q[:, [1, 2, 3, 0]]
  log.facts.update(root_pos_unit=pos_unit, quat_order_in=quat_order, up_axis=up_axis,
                   root_height_min_max=[float(pos[:, 2].min()), float(pos[:, 2].max())])
  if not fabricated and not (0.3 < float(np.median(pos[:, 2])) < 1.3):
    log.warn(f"median root height {float(np.median(pos[:, 2])):.2f} m is outside 0.3-1.3 m: unit or up axis wrong?")

  # --- fps ------------------------------------------------------------------------
  tt = d["time"]
  fps_src = None
  if fps is not None:
    fps_src = "--fps flag"
  else:
    for src in (meta if isinstance(meta, dict) else {}, doc if isinstance(doc, dict) else {}):
      k = _pick(src, "fps", overrides) if isinstance(src, dict) else None
      if k and isinstance(src[k], (int, float)) and src[k] > 0:
        fps, fps_src = float(src[k]), f"file key '{k}'"
        break
      k = _pick(src, "dt", overrides) if isinstance(src, dict) else None
      if k and isinstance(src[k], (int, float)) and src[k] > 0:
        fps, fps_src = 1.0 / float(src[k]), f"file key '{k}' (1/dt)"
        break
    if fps is None and tt is not None and len(tt) == T:
      dts = np.diff(tt)
      dt = float(np.median(dts))
      if dt > 0:
        if dt > 5:                               # ms timestamps
          dt /= 1000.0
          log.assume("timestamps look like milliseconds")
        fps, fps_src = 1.0 / dt, "median timestamp step"
        jitter = float(np.abs(dts - np.median(dts)).max() / np.median(dts))
        if jitter > 0.05:
          log.warn(f"timestamps are irregular (max step deviation {jitter * 100:.0f}%): resample before training")
  if fps is None:
    fps, fps_src = default_fps, f"DEFAULT {default_fps} (briefing 14 Dec says 30 fps; nothing in the file)"
    log.warn(f"fps not found in the file: assumed {default_fps}. Check the real clip length (expect 600 frames = 20 s).")
  log.assume(f"fps {fps:g} from {fps_src}")
  log.facts.update(fps=fps, duration_s=T / fps)

  csv = np.concatenate([pos, q_xyzw, out_j], axis=1)
  if not np.isfinite(csv).all():
    raise ConvertError("non-finite values in the result")
  # sanity: per-frame joint jump (fps wrong or unit wrong -> huge)
  step = float(np.abs(np.diff(out_j, axis=0)).max()) if T > 1 else 0.0
  log.facts["max_joint_step_rad"] = step
  if step > 0.8:
    log.warn(f"largest joint step between frames is {step:.2f} rad: degrees read as radians, or fps too low?")
  return csv, fps, log


def inspect(doc, maxdepth: int = 3) -> str:
  """Compact structure dump: first thing to run on the real file."""
  lines: list[str] = []

  def walk(v, path, depth):
    pad = "  " * depth
    if isinstance(v, dict):
      lines.append(f"{pad}{path or '<root>'}: object, {len(v)} keys")
      if depth < maxdepth:
        for k, x in list(v.items())[:40]:
          walk(x, str(k), depth + 1)
    elif isinstance(v, list):
      kind = type(v[0]).__name__ if v else "empty"
      lines.append(f"{pad}{path}: list[{len(v)}] of {kind}")
      if v and depth < maxdepth and isinstance(v[0], (dict, list)):
        walk(v[0], path + "[0]", depth + 1)
    else:
      lines.append(f"{pad}{path}: {type(v).__name__} = {str(v)[:60]}")

  walk(doc, "", 0)
  return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--in", dest="inp", required=True)
  p.add_argument("--out", default=None)
  p.add_argument("--robot", default="g1_23")
  p.add_argument("--inspect", action="store_true", help="only print the JSON structure")
  p.add_argument("--strict", action="store_true", help="any WARN is an error (exit 2)")
  p.add_argument("--fps", type=float, default=None)
  p.add_argument("--angle_unit", default="auto", choices=["auto", "rad", "deg"])
  p.add_argument("--pos_unit", default="auto", choices=["auto", "m", "cm", "mm"])
  p.add_argument("--quat_order", default="auto", choices=["auto", "wxyz", "xyzw"])
  p.add_argument("--up_axis", default="auto", choices=["auto", "y", "z"])
  p.add_argument("--flat_layout", default="auto")
  p.add_argument("--field", action="append", default=[], metavar="ROLE=KEY",
                 help="force a field: joint_pos, joint_names, root_pos, root_quat, root, time, fps, dt, frames")
  p.add_argument("--joint_names", default=None, help="comma list when the file has no names")
  p.add_argument("--no_fill", action="store_true", help="missing joints are an error")
  a = p.parse_args(argv)
  with open(a.inp) as f:
    doc = json.load(f)
  if a.inspect:
    print(inspect(doc))
    return 0
  if not a.out:
    print("error: --out needed", file=sys.stderr)
    return 2
  overrides = dict(x.split("=", 1) for x in a.field)
  if a.joint_names:
    if isinstance(doc, dict):
      doc = {**doc, "joint_names": a.joint_names.split(",")}
  try:
    csv, fps, log = convert(doc, a.robot, overrides=overrides, fps=a.fps, angle_unit=a.angle_unit,
                            pos_unit=a.pos_unit, quat_order=a.quat_order, up_axis=a.up_axis,
                            flat_layout=a.flat_layout, fill_missing=not a.no_fill)
  except ConvertError as e:
    print(f"error: {e}\n--inspect shows the file's structure.", file=sys.stderr)
    return 2
  print(f"converted {a.inp}: {csv.shape[0]} frames x {csv.shape[1]} cols, {fps:g} fps, {csv.shape[0] / fps:.1f} s")
  print("ASSUMED:")
  for m in log.assumed:
    print(f"  - {m}")
  for m in log.warns:
    print(f"  WARN {m}")
  if a.strict and log.warns:
    print("error: --strict and there are warnings; fix the flags above", file=sys.stderr)
    return 2
  os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
  np.savetxt(a.out, csv, delimiter=",", fmt="%.8g")
  with open(os.path.splitext(a.out)[0] + ".convert.json", "w") as f:
    json.dump({"input": a.inp, "robot": a.robot, "assumed": log.assumed, "warnings": log.warns,
               "facts": log.facts}, f, indent=1)
  print(f"wrote {a.out} (+ .convert.json)\nnext: python pipeline/prep_motion.py --input_csv {a.out} "
        f"--out_dir runs/<clip> --robot {a.robot} --input_fps {fps:g}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
