"""Keyframes (YAML) -> reference clip (ref.npz, 50 fps) + pipeline CSV, and clip blending.

    python tools/safety/keyframes.py build  poses.yaml --robot-profile robots/profiles/g1_23.yaml \
        --train-xml <bundle>/g1_23_scene.xml --n-bodies 30 --out out_dir
    python tools/safety/keyframes.py blend  a.npz b.npz --blend-s 1.5 --out out.npz  (same flags)

YAML:
    interp: pchip          # pchip (smooth, no overshoot) | smoothstep (stops at every keyframe)
    start_from_default: true   # insert the default stance at t=0 if the first keyframe is later
    return_to_default_s: 1.5   # optional: extra keyframe back to the default stance
    keyframes:
      - t: 1.0
        pose: {left_shoulder_pitch_joint: -1.2, right_shoulder_pitch_joint: -1.2}   # others hold
        root: {x: 0.0, y: 0.0, yaw_deg: 0.0}                                         # others hold
        hold: 0.5          # optional: stay here this many seconds
Pelvis height is automatic: the lowest foot origin stays at its standing height.
Only upright pelvis (yaw changes only). Joint values outside the hard limits are an error.
The CSV (30 fps, root xyz, quat xyzw, joints in profile order) is only written for g1_23, the one robot
whose pipeline CSV layout we have checked; for r1 use the npz.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import yaml

if __name__ == "__main__":
  sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tools.safety import motion_tools as mt  # pylint: disable=wrong-import-position

FPS_NPZ = 50.0
FPS_CSV = 30.0


# ---------------------------------------------------------------- interpolation
def _pchip_slopes(t: np.ndarray, y: np.ndarray) -> np.ndarray:
  """Fritsch-Carlson monotone slopes, y [K, D]."""
  K = len(t)
  if K == 1:
    return np.zeros_like(y)
  h = np.diff(t)[:, None]
  d = np.diff(y, axis=0) / h
  m = np.zeros_like(y)
  if K == 2:
    return np.repeat(d[:1], 2, axis=0)
  same = d[:-1] * d[1:] > 0
  w1 = 2 * h[1:] + h[:-1]
  w2 = h[1:] + 2 * h[:-1]
  with np.errstate(divide="ignore", invalid="ignore"):
    harm = (w1 + w2) / (w1 / np.where(d[:-1] == 0, 1, d[:-1]) + w2 / np.where(d[1:] == 0, 1, d[1:]))
  m[1:-1] = np.where(same, harm, 0.0)

  def end(h0, h1, d0, d1):
    s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    s = np.where(np.sign(s) != np.sign(d0), 0.0, s)
    return np.where((np.sign(d0) != np.sign(d1)) & (np.abs(s) > 3 * np.abs(d0)), 3 * d0, s)
  m[0] = end(h[0], h[1], d[0], d[1])
  m[-1] = end(h[-1], h[-2], d[-1], d[-2])
  return m


def sample(t_key: np.ndarray, y_key: np.ndarray, t: np.ndarray, kind: str) -> np.ndarray:
  """Values of the curve through (t_key, y_key [K, D]) at times t (held outside the range)."""
  K = len(t_key)
  tc = np.clip(t, t_key[0], t_key[-1])
  if K == 1:
    return np.repeat(y_key[:1], len(t), axis=0)
  i = np.clip(np.searchsorted(t_key, tc, side="right") - 1, 0, K - 2)
  h = (t_key[i + 1] - t_key[i])[:, None]
  s = ((tc - t_key[i])[:, None]) / h
  y0, y1 = y_key[i], y_key[i + 1]
  if kind == "smoothstep":
    a = s * s * (3 - 2 * s)
    return y0 + (y1 - y0) * a
  m = _pchip_slopes(t_key, y_key)
  h00 = 2 * s**3 - 3 * s**2 + 1
  h10 = s**3 - 2 * s**2 + s
  h01 = -2 * s**3 + 3 * s**2
  h11 = s**3 - s**2
  return h00 * y0 + h10 * h * m[i] + h01 * y1 + h11 * h * m[i + 1]


# ---------------------------------------------------------------- spec -> keys
def parse_spec(spec: dict, rig: mt.Rig) -> dict:
  names = list(rig.prof["joints"])
  idx = {n: i for i, n in enumerate(names)}
  kind = spec.get("interp", "pchip")
  if kind not in ("pchip", "smoothstep"):
    raise ValueError(f"interp must be pchip or smoothstep, got {kind!r}")
  kfs = spec.get("keyframes")
  if not kfs:
    raise ValueError("no keyframes")
  cur_q = rig.default.copy()
  cur_r = np.zeros(3)  # x, y, yaw
  times, qs, rs = [], [], []

  def add(t, q, r):
    if times and t <= times[-1] + 1e-9:
      raise ValueError(f"keyframe times must increase: {t} after {times[-1]}")
    times.append(float(t)); qs.append(q.copy()); rs.append(r.copy())

  if spec.get("start_from_default", True) and float(kfs[0]["t"]) > 0:
    add(0.0, cur_q, cur_r)
  for n, kf in enumerate(kfs):
    if "t" not in kf:
      raise ValueError(f"keyframe {n} has no t")
    for name, v in (kf.get("pose") or {}).items():
      if name not in idx:
        raise ValueError(f"keyframe {n}: unknown joint {name!r}. Joints: {names}")
      lo, hi = rig.limits[idx[name]]
      if not lo <= float(v) <= hi:
        raise ValueError(f"keyframe {n} (t={kf['t']}): {name}={v} outside the limit [{lo:.3f}, {hi:.3f}] rad")
      cur_q[idx[name]] = float(v)
    root = kf.get("root") or {}
    bad = set(root) - {"x", "y", "yaw_deg"}
    if bad:
      raise ValueError(f"keyframe {n}: unknown root keys {sorted(bad)} (x, y, yaw_deg)")
    for k, j, sc in (("x", 0, 1.0), ("y", 1, 1.0), ("yaw_deg", 2, np.pi / 180)):
      if k in root:
        cur_r[j] = float(root[k]) * sc
    add(kf["t"], cur_q, cur_r)
    if float(kf.get("hold", 0)) > 0:
      add(float(kf["t"]) + float(kf["hold"]), cur_q, cur_r)
  back = float(spec.get("return_to_default_s", 0))
  if back > 0:
    add(times[-1] + back, rig.default, cur_r)
  return {"kind": kind, "t": np.array(times), "q": np.array(qs), "r": np.array(rs)}


def _root_for(rig: mt.Rig, r: np.ndarray, q: np.ndarray):
  """Pelvis pose per frame: xy/yaw from r, z so that the lowest foot origin stays at standing height."""
  T = len(q)
  pos = np.zeros((T, 3))
  quat = np.zeros((T, 4))
  for k in range(T):
    quat[k] = mt.qz(r[k, 2])
    pos[k] = (r[k, 0], r[k, 1], 0.0)
    bp, _ = rig.fk.poses(pos[k], quat[k], q[k])
    pos[k, 2] = rig.default_foot_z - bp[rig.feet, 2].min()
  return pos, quat


def build(spec: dict, rig: mt.Rig) -> tuple:
  """Returns (clip at 50 fps, csv motion at 30 fps, key info)."""
  key = parse_spec(spec, rig)
  total = key["t"][-1]
  out = {}
  for fps in (FPS_NPZ, FPS_CSV):
    n = int(round(total * fps)) + 1
    t = np.arange(n) / fps
    q = sample(key["t"], key["q"], t, key["kind"])
    r = sample(key["t"], key["r"], t, key["kind"])
    out[fps] = (q, *_root_for(rig, r, q), r)
  q, pos, quat, _ = out[FPS_NPZ]
  clip = mt.assemble(rig, pos, quat, q, FPS_NPZ)
  q3, pos3, quat3, _ = out[FPS_CSV]
  xyzw = np.concatenate([quat3[:, 1:], quat3[:, :1]], axis=1)
  csv = np.concatenate([pos3, xyzw, q3], axis=1)
  return clip, csv, key


# ---------------------------------------------------------------- reports
def check(rig: mt.Rig, clip: dict, csv: np.ndarray | None, robot: str) -> dict:
  rep = {"clip": mt.lint_clip(rig, clip, collisions=True)}
  if csv is not None and robot == "g1_23":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from pipeline import prep_motion  # pylint: disable=g-import-not-at-top
    pr = prep_motion.lint_clip(csv, FPS_CSV, 1.0)
    rep["pipeline_lint"] = {"ok": pr["ok"], "flags": pr["flags"], "worst": pr["worst"]}
  rep["ok"] = bool(rep["clip"]["ok"] and rep.get("pipeline_lint", {"ok": True})["ok"])
  return rep


def _json_default(o):
  if isinstance(o, (np.floating, np.integer)):
    return o.item()
  if isinstance(o, np.ndarray):
    return o.tolist()
  if isinstance(o, np.bool_):
    return bool(o)
  raise TypeError(type(o))


def _rig(args) -> tuple:
  with open(args.robot_profile, encoding="utf-8") as f:
    prof = yaml.safe_load(f)
  return mt.Rig(args.train_xml, prof, args.n_bodies), prof


def main(argv=None) -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = p.add_subparsers(dest="cmd", required=True)
  for name in ("build", "blend"):
    s = sub.add_parser(name)
    s.add_argument("--robot-profile", required=True)
    s.add_argument("--train-xml", required=True)
    s.add_argument("--n-bodies", type=int, required=True)
    s.add_argument("--out", required=True)
  b = sub.choices["build"]
  b.add_argument("spec")
  c = sub.choices["blend"]
  c.add_argument("clips", nargs="+")
  c.add_argument("--blend-s", type=float, default=1.5)
  a = p.parse_args(argv)
  rig, prof = _rig(a)
  robot = prof.get("name", "")
  if a.cmd == "build":
    with open(a.spec, encoding="utf-8") as f:
      spec = yaml.safe_load(f)
    clip, csv, key = build(spec, rig)
    os.makedirs(a.out, exist_ok=True)
    mt.save_clip(os.path.join(a.out, "ref.npz"), clip)
    wrote = ["ref.npz"]
    if robot == "g1_23":
      np.savetxt(os.path.join(a.out, "ref.csv"), csv, delimiter=",", fmt="%.6f")
      wrote.append("ref.csv")
    rep = check(rig, clip, csv, robot)
    rep.update(duration_s=mt.duration_s(clip), keyframes=len(key["t"]), wrote=wrote)
  else:
    clips = [mt.load_clip(c_, rig.nj) for c_ in a.clips]
    clip = mt.chain(rig, clips, a.blend_s)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    mt.save_clip(a.out, clip)
    rep = check(rig, clip, None, robot)
    rep.update(duration_s=mt.duration_s(clip), wrote=[a.out])
    a.out = os.path.dirname(os.path.abspath(a.out))
  with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
    json.dump(rep, f, indent=1, default=_json_default)
  print(json.dumps({k: rep[k] for k in ("ok", "duration_s", "wrote")}, default=_json_default))
  for k in ("fails", "warns"):
    for m in rep["clip"].get(k, []):
      print(f"  {k[:-1].upper()}: {m}")
  return 0 if rep["ok"] else 1


if __name__ == "__main__":
  sys.exit(main())
