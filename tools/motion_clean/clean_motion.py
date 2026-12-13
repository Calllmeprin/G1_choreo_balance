"""Auto-clean a reference motion BEFORE training: find, then (opt-in) fix.

Why: a clip with a joint pressed past its stop, a 40 rad/s glitch, a pelvis
tilted 47 deg for 0.2 s (walk1 at ~148 s) or feet that skate on the floor
costs a full GPU run before anyone notices. prep_motion.py lint already flags
root height/tilt/speed; this tool adds the robot-model checks (joint range,
per-joint speed, foot sliding via forward kinematics) and can repair them.

  # report only (default): nothing is written except the report
  python tools/motion_clean/clean_motion.py --robot g1_29 --csv walk1.csv \
      --report runs/clean/walk1.json

  # fix: clamp to range, low-pass, speed-limit, pin stance feet, then keep the
  # longest window with no hard flag (tilted / low root)
  python tools/motion_clean/clean_motion.py --robot g1_29 --csv walk1.csv \
      --fix smooth,speed,limits,slide,trim --out runs/clean/walk1_clean.csv

Checks (per frame, on the CSV timeline; times in the report are seconds):
  joint_range    q outside [lo + margin, hi - margin] of the MJCF hard range
  joint_speed    |dq/dt| > joint_vel_max (forward difference, like lint)
  joint_accel    |d2q/dt2| > joint_acc_max  (retarget jitter)
  tilted_root    pelvis tilt > tilt_max_deg
  low_root       pelvis z < root_z_min
  foot_slide     a foot that is on the floor (low + not lifting) moves
                 horizontally faster than slide_vel_max
Hard flags (tilted_root, low_root) are what --fix trim cuts out. The rest is
repaired in place by the other fixes.

Fixes (each opt-in, applied in this order whatever order you list them):
  smooth  zero-phase Butterworth low-pass (joints, root pos, root quat)
  speed   rate limiter: |dq| <= joint_vel_max * dt per frame (lags only
          where the source is too fast, catches up afterwards)
  limits  clamp joints into [lo + margin, hi - margin]
  slide   root x/y correction so the stance foot (or feet) does not move
          horizontally (needs MuJoCo for forward kinematics)
  trim    keep the longest window without hard flags (>= trim_min_s)

Output CSV keeps the INPUT layout (a 36-col G1-29 clip cleaned for g1_23/r1 is
written back as 36 cols), so new_clip.sh/prep_motion map it like the original.
For R1 the checks run on the unscaled G1 root (the pipeline scales it later),
so R1 foot/height numbers are approximate.

numpy + scipy + pyyaml + MuJoCo (joint ranges, foot FK).
UNTESTED on a trained policy: cleaned clips have not been trained on yet.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

import numpy as np
from scipy.signal import butter, filtfilt

_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, _REPO)
from robots import robot_config  # pylint: disable=wrong-import-position

# MJCF used for joint ranges + forward kinematics. Machine-specific defaults
# (NUBNIB paths); override with --xml or $CLEAN_XML_<ROBOT>.
_HOME = os.path.expanduser("~")
DEFAULT_XML = {
    "g1_29": os.path.join(_HOME, "mujoco_playground/.local/github.com_google-"
                          "deepmind_mujoco_menagerie/HEAD/unitree_g1/g1_mjlab.xml"),
    "g1_23": os.path.join(_HOME, "src/G1_choreo_balance-ready/runs/mjcf/"
                          "g1_23_mjcf/g1_23_scene.xml"),
    "r1": os.path.join(_HOME, "src/G1_choreo_balance-ready/runs/mjcf/"
                       "r1_mjcf/r1_scene.xml"),
}
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
HARD_FLAGS = ("tilted_root", "low_root")


@dataclasses.dataclass
class Thresholds:
  """All thresholds; --set name=value overrides any of them."""
  joint_margin_rad: float = 0.02    # --fix limits keeps joints this far inside
  joint_range_tol_rad: float = 1e-3 # flag only past the HARD range by > tol
                                    # (LAFAN retargets sit exactly AT the stop
                                    # a lot; that is reported as at_stop_frac)
  joint_vel_max: float = 20.0       # rad/s (lint uses 20; safety gate 30)
  joint_acc_max: float = 800.0      # rad/s^2, jitter detector only
  tilt_max_deg: float = 45.0        # same as prep_motion lint
  root_z_min: float | None = None   # None -> robot config lint value
  contact_z_m: float = 0.01         # foot "on floor" = within this of the
                                    # clip's own floor level (5th percentile)
  contact_vz_max: float = 0.15      # m/s, a lifting foot is not in contact
  slide_vel_max: float = 0.20       # m/s horizontal while in contact
  min_seg_s: float = 0.1            # ignore foot_slide blips shorter than this
  smooth_hz: float = 6.0            # low-pass cutoff for --fix smooth
  trim_min_s: float = 4.0           # shortest window --fix trim may return
  trim_pad_s: float = 0.5           # stay this far away from a hard flag


# ---------------------------------------------------------------------------
# Robot model: joint ranges (+ optional FK) from the MJCF.
# ---------------------------------------------------------------------------


class Model:
  """Joint ranges in CSV joint order, and forward kinematics for the feet."""

  def __init__(self, cfg: robot_config.RobotConfig, xml: str | None):
    self.cfg = cfg
    self.mj = None
    xml = xml or os.environ.get(f"CLEAN_XML_{cfg.name.upper()}") \
        or DEFAULT_XML.get(cfg.name)
    try:
      import mujoco  # pylint: disable=import-outside-toplevel
    except ImportError:
      mujoco = None
    if mujoco is None or not xml or not os.path.exists(xml):
      raise SystemExit(f"[clean] need MuJoCo + an MJCF for {cfg.name}"
                       f" (got xml={xml}); pass --xml")
    self.mujoco = mujoco
    self.mj = mujoco.MjModel.from_xml_path(xml)
    self.data = mujoco.MjData(self.mj)
    self.xml = xml
    # CSV joint i -> qpos address / range, matched by joint NAME.
    self.qadr, lo, hi = [], [], []
    for n in cfg.joint_names:
      j = self.mj.joint(n)
      self.qadr.append(int(j.qposadr[0]))
      lo.append(float(j.range[0]))
      hi.append(float(j.range[1]))
    self.lo, self.hi = np.array(lo), np.array(hi)
    free = [i for i in range(self.mj.njnt)
            if self.mj.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE]
    self.root_q = int(self.mj.jnt_qposadr[free[0]])
    self.feet = [self.mj.body(b).id for b in FOOT_BODIES]

  def feet_pos(self, motion: np.ndarray) -> np.ndarray:
    """World position of both foot bodies per frame -> [T, 2, 3]."""
    mujoco, m, d = self.mujoco, self.mj, self.data
    out = np.zeros((motion.shape[0], len(self.feet), 3))
    r = self.root_q
    for t, f in enumerate(motion):
      d.qpos[r:r + 3] = f[0:3]
      d.qpos[r + 3:r + 7] = [f[6], f[3], f[4], f[5]]   # xyzw -> wxyz
      d.qpos[self.qadr] = f[7:]
      mujoco.mj_kinematics(m, d)
      out[t] = d.xpos[self.feet]
    return out


# ---------------------------------------------------------------------------
# Analysis.
# ---------------------------------------------------------------------------


def _segments(mask: np.ndarray, dt: float, min_s: float = 0.0) -> list:
  """bool per frame -> [[t0, t1], ...] seconds; drops runs shorter than min_s."""
  segs, start = [], None
  for i, v in enumerate(list(mask) + [False]):
    if v and start is None:
      start = i
    elif not v and start is not None:
      if (i - start) * dt >= min_s:
        segs.append([round(start * dt, 2), round(i * dt, 2)])
      start = None
  return segs


def _tilt_deg(q_xyzw: np.ndarray) -> np.ndarray:
  q = q_xyzw / np.linalg.norm(q_xyzw, axis=1, keepdims=True)
  return np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 0]**2 + q[:, 1]**2), -1, 1)))


def foot_contact(feet: np.ndarray, dt: float, th: Thresholds):
  """Contact mask [T, 2] and horizontal speed [T, 2] from foot trajectories.

  The floor level is the clip's own 5th-percentile foot height (retargeted
  clips are rarely exactly at z = 0). A foot is "on the floor" when it is
  within contact_z_m of that level and not moving up/down fast.
  """
  z = feet[:, :, 2]
  floor = np.percentile(z, 5, axis=0)
  v = np.gradient(feet, dt, axis=0)
  vxy = np.linalg.norm(v[:, :, 0:2], axis=2)
  contact = (z < floor + th.contact_z_m) & (np.abs(v[:, :, 2]) < th.contact_vz_max)
  return contact, vxy


def analyze(motion: np.ndarray, fps: float, model: Model,
            th: Thresholds) -> dict:
  """JSON-able report: per-check segments (s), counts and worst values."""
  dt = 1.0 / fps
  q = motion[:, 7:]
  names = model.cfg.joint_names
  zmin = th.root_z_min if th.root_z_min is not None \
      else model.cfg.lint_min_root_height_m

  over = np.maximum(model.lo - q, q - model.hi)     # > 0 = past the hard stop
  at_stop = np.maximum((model.lo + th.joint_margin_rad) - q,
                       q - (model.hi - th.joint_margin_rad)) > 0
  dq = np.vstack([np.zeros((1, q.shape[1])), np.diff(q, axis=0)]) / dt
  ddq = np.vstack([np.zeros((1, q.shape[1])), np.diff(dq, axis=0)]) / dt
  tilt = _tilt_deg(motion[:, 3:7])
  z = motion[:, 2]

  def per_joint(mask2d, val2d):
    """Joints that ever trip a check, worst first."""
    out = []
    for j in np.where(mask2d.any(axis=0))[0]:
      out.append({"joint": names[j], "frames": int(mask2d[:, j].sum()),
                  "worst": round(float(val2d[:, j].max()), 3)})
    return sorted(out, key=lambda r: -r["worst"])

  checks = {}
  m = over > th.joint_range_tol_rad
  checks["joint_range"] = {"mask": m.any(1), "joints": per_joint(m, over),
                           "worst": float(over.max()),
                           # frames with some joint within margin of its stop
                           "at_stop_frac": round(float(at_stop.any(1).mean()), 3)}
  m = np.abs(dq) > th.joint_vel_max
  checks["joint_speed"] = {"mask": m.any(1), "joints": per_joint(m, np.abs(dq)),
                           "worst": float(np.abs(dq).max())}
  m = np.abs(ddq) > th.joint_acc_max
  checks["joint_accel"] = {"mask": m.any(1), "joints": per_joint(m, np.abs(ddq)),
                           "worst": float(np.abs(ddq).max())}
  checks["tilted_root"] = {"mask": tilt > th.tilt_max_deg,
                           "worst": float(tilt.max())}
  checks["low_root"] = {"mask": z < zmin, "worst": float(z.min())}

  feet = model.feet_pos(motion)
  contact, vxy = foot_contact(feet, dt, th)
  slide = contact & (vxy > th.slide_vel_max)
  # sliding distance while in contact (all contact frames, not just flagged)
  slide_dist = float((vxy * contact).sum() * dt)
  checks["foot_slide"] = {
      "mask": slide.any(1), "min_s": th.min_seg_s,
      "worst": float((vxy * contact).max()),
      "contact_frac": round(float(contact.any(1).mean()), 3),
      "contact_drift_m": round(slide_dist, 3),
      "contact_vxy_median": round(float(np.median(vxy[contact])) if contact.any() else 0.0, 3),
      "contact_drift_m_per_min": round(slide_dist / (len(motion) * dt / 60), 3)}

  rep = {"frames": int(len(motion)), "fps": fps,
         "duration_s": round((len(motion) - 1) * dt, 3),
         "robot": model.cfg.name, "xml": model.xml, "flags": {}, "worst": {},
         "detail": {}}
  for k, c in checks.items():
    segs = _segments(c.pop("mask"), dt, c.pop("min_s", 0.0))
    rep["worst"][k] = round(c.pop("worst"), 3)
    if segs:
      rep["flags"][k] = segs
    if c:
      rep["detail"][k] = c
  rep["hard_flags"] = [k for k in HARD_FLAGS if k in rep["flags"]]
  rep["ok"] = not rep["flags"]
  return rep


# ---------------------------------------------------------------------------
# Fixes.
# ---------------------------------------------------------------------------


def fix_limits(m: np.ndarray, model: Model, th: Thresholds) -> np.ndarray:
  out = m.copy()
  out[:, 7:] = np.clip(m[:, 7:], model.lo + th.joint_margin_rad,
                       model.hi - th.joint_margin_rad)
  return out


def fix_smooth(m: np.ndarray, fps: float, th: Thresholds) -> np.ndarray:
  """Zero-phase low-pass (no lag). Quaternion: sign-continuous, then renorm."""
  if m.shape[0] < 16 or th.smooth_hz >= fps / 2:
    return m.copy()
  b, a = butter(2, th.smooth_hz / (fps / 2))
  out = m.copy()
  qt = m[:, 3:7].copy()
  for t in range(1, len(qt)):                 # q and -q are the same rotation
    if np.dot(qt[t], qt[t - 1]) < 0:
      qt[t] = -qt[t]
  out[:, 3:7] = qt
  cols = [0, 1, 2, 3, 4, 5, 6] + list(range(7, m.shape[1]))
  out[:, cols] = filtfilt(b, a, out[:, cols], axis=0, padlen=min(15, len(m) - 1))
  out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
  return out


def fix_speed(m: np.ndarray, fps: float, th: Thresholds) -> np.ndarray:
  """Rate limiter on joints: each frame moves at most joint_vel_max / fps."""
  out = m.copy()
  step = th.joint_vel_max / fps
  for t in range(1, len(m)):
    out[t, 7:] = out[t - 1, 7:] + np.clip(m[t, 7:] - out[t - 1, 7:], -step, step)
  return out


def fix_slide(m: np.ndarray, fps: float, model: Model,
              th: Thresholds) -> np.ndarray:
  """Shift root x/y so in-contact feet stay put (classic foot-skate cleanup).

  Per frame, the root's horizontal velocity is corrected by minus the mean
  horizontal velocity of the feet in contact. Root height, orientation and
  joints are untouched. Rotation-induced foot motion is ignored (small).
  """
  dt = 1.0 / fps
  feet = model.feet_pos(m)
  contact, _ = foot_contact(feet, dt, th)
  vfoot = np.diff(feet[:, :, 0:2], axis=0)           # [T-1, 2, 2] per frame
  c = contact[1:] & contact[:-1]                      # in contact both frames
  w = c.sum(1, keepdims=True)
  corr = -(vfoot * c[:, :, None]).sum(1) / np.maximum(w, 1)
  out = m.copy()
  out[1:, 0:2] += np.cumsum(corr, axis=0)
  return out


def fix_trim(m: np.ndarray, fps: float, rep: dict,
             th: Thresholds) -> tuple[np.ndarray, list]:
  """Longest window free of hard flags (+-pad). Returns (motion, [t0, t1])."""
  dt = 1.0 / fps
  bad = np.zeros(len(m), bool)
  pad = int(round(th.trim_pad_s * fps))
  for k in HARD_FLAGS:
    for t0, t1 in rep["flags"].get(k, []):
      bad[max(0, int(t0 * fps) - pad):int(round(t1 * fps)) + pad + 1] = True
  best, start = (0, 0), None
  for i, b in enumerate(list(bad) + [True]):
    if not b and start is None:
      start = i
    elif b and start is not None:
      if i - start > best[1] - best[0]:
        best = (start, i)
      start = None
  if (best[1] - best[0]) * dt < th.trim_min_s:
    raise SystemExit(f"[clean] no clean window >= {th.trim_min_s} s")
  return m[best[0]:best[1]], [best[0], best[1]]


# limits AFTER smooth/speed: the low-pass rings a little at a hard clamp, so
# clamping first and smoothing second pushes joints back past the stop.
FIX_ORDER = ("smooth", "speed", "limits", "slide", "trim")


def clean(m: np.ndarray, fps: float, model: Model, th: Thresholds,
          fixes: list[str]) -> tuple[np.ndarray, dict]:
  """Runs analyze -> fixes (in FIX_ORDER) -> analyze. Returns (motion, report)."""
  bad = [f for f in fixes if f not in FIX_ORDER]
  if bad:
    raise SystemExit(f"[clean] unknown fix {bad}; choose from {FIX_ORDER}")
  before = analyze(m, fps, model, th)
  out, info = m, {}
  for f in FIX_ORDER:
    if f not in fixes:
      continue
    if f == "limits":
      out = fix_limits(out, model, th)
    elif f == "smooth":
      out = fix_smooth(out, fps, th)
    elif f == "speed":
      out = fix_speed(out, fps, th)
    elif f == "slide":
      out = fix_slide(out, fps, model, th)
    elif f == "trim":
      # trim on the CURRENT motion's hard flags (fixes do not touch the root
      # tilt/height, so this equals the original flags)
      out, fr = fix_trim(out, fps, analyze(out, fps, model, th), th)
      info["trim_frames"] = fr
      info["trim_window_s"] = [round(fr[0] / fps, 2), round(fr[1] / fps, 2)]
  rep = {"before": before, "fixes": [f for f in FIX_ORDER if f in fixes],
         **info}
  if fixes:
    after = analyze(out, fps, model, th)
    rep["after"] = after
    # how far the fixes moved the joints (rad), to spot over-aggressive fixes
    if "trim" not in fixes:
      d = np.abs(out[:, 7:] - m[:, 7:])
      rep["joint_change_rad"] = {"mean": round(float(d.mean()), 4),
                                 "p99": round(float(np.percentile(d, 99)), 4),
                                 "max": round(float(d.max()), 4)}
  return out, rep


def summary_line(name: str, r: dict) -> str:
  f = r["flags"]
  parts = [f"{k}:{len(v)}seg" for k, v in f.items()]
  fs = r["detail"].get("foot_slide", {})
  return (f"{name:28s} {r['duration_s']:7.1f}s  "
          f"{'OK ' if r['ok'] else 'FLAG'} {' '.join(parts) or '-'}  "
          f"| past_stop {r['worst']['joint_range']:+.3f} at_stop"
          f" {r['detail']['joint_range']['at_stop_frac']:.2f} vel {r['worst']['joint_speed']:.1f}"
          f" tilt {r['worst']['tilted_root']:.1f} drift"
          f" {fs.get('contact_drift_m_per_min', 0):.2f} m/min"
          f" (stance v med {fs.get('contact_vxy_median', 0):.2f} m/s)")


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--csv", required=True)
  ap.add_argument("--robot", default=None, help="robots/<name>.yaml (default $ROBOT/g1_29)")
  ap.add_argument("--xml", default=None, help="MJCF for ranges + FK")
  ap.add_argument("--fps", type=float, default=None, help="CSV rate (default robot cfg)")
  ap.add_argument("--fix", default="", help=f"comma list of {','.join(FIX_ORDER)}")
  ap.add_argument("--out", help="cleaned CSV (required with --fix)")
  ap.add_argument("--report", help="JSON report path (default <out>.clean.json)")
  ap.add_argument("--set", action="append", default=[], help="threshold=value")
  a = ap.parse_args(argv)

  cfg = robot_config.load(a.robot)
  th = Thresholds()
  for kv in a.set:
    k, v = kv.split("=", 1)
    if not hasattr(th, k):
      ap.error(f"unknown threshold {k}")
    setattr(th, k, None if v.lower() == "none" else float(v))
  fps = a.fps or cfg.csv_input_fps
  raw = np.loadtxt(a.csv, delimiter=",", ndmin=2)
  m = robot_config.map_csv_columns(raw, cfg)
  if m.shape[1] != cfg.csv_num_cols:
    ap.error(f"{a.csv}: {m.shape[1]} columns, {cfg.name} needs {cfg.csv_num_cols}")
  fixes = [f for f in a.fix.split(",") if f]
  if fixes and not a.out:
    ap.error("--fix needs --out")
  model = Model(cfg, a.xml)
  out, rep = clean(m, fps, model, th, fixes)
  rep["source"] = os.path.abspath(a.csv)
  rep["thresholds"] = dataclasses.asdict(th)
  print(summary_line(os.path.basename(a.csv) + " before", rep["before"]))
  if "after" in rep:
    print(summary_line(os.path.basename(a.csv) + " after", rep["after"]))
  if a.out:
    if m is not raw:
      # Input was another robot's CSV mapped by joint name (e.g. a 36-col
      # G1-29 clip for g1_23/r1): write back in the INPUT layout, so the
      # pipeline maps it exactly as it would map the original (R1 root
      # scaling etc. stays the pipeline's job). Unmapped columns: untouched.
      src = robot_config.load(cfg.csv_source_robot)
      f0, f1 = rep.get("trim_frames", [0, len(raw)])
      w = raw[f0:f1].copy()
      w[:, 0:7] = out[:, 0:7]
      for i, n in enumerate(cfg.joint_names):
        if n in src.joint_names:
          w[:, 7 + src.joint_names.index(n)] = out[:, 7 + i]
      out = w
      rep["written_layout"] = src.name
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    np.savetxt(a.out, out, delimiter=",", fmt="%.6f")
  rpath = a.report or (os.path.splitext(a.out)[0] + ".clean.json" if a.out else None)
  if rpath:
    os.makedirs(os.path.dirname(os.path.abspath(rpath)) or ".", exist_ok=True)
    with open(rpath, "w") as f:
      json.dump(rep, f, indent=1)
  # exit 3 = hard flags remain in what we hand to training
  final = rep.get("after", rep["before"])
  return 3 if final["hard_flags"] else 0


if __name__ == "__main__":
  sys.exit(main())
