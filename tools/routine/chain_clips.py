"""Chain several clips into ONE routine: stance -> clip -> blend -> clip -> stance.

Judging = movement accuracy + continuity, and the final runs on a real robot,
so a routine must start and end in the robot's default stance and every join
("seam") must be smooth. This tool builds that reference motion; the policy is
then trained on it like any other clip (pipeline/new_clip.sh), and the eval
scores the seams (eval/seams.py).

  python tools/routine/chain_clips.py routine.yaml --out runs/routines/r1.csv

routine.yaml:

  csv_robot: g1_29        # column layout of the CSVs (default g1_29)
  fps: 30                 # output fps = 30 (what new_clip.sh assumes); optional
  stance_hold_s: 1.0      # hold the default stance at start and end
  stance_blend_s: 1.5     # stance <-> first/last clip transition
  blend_s: 1.0            # default clip <-> clip transition
  clips:
    - {csv: ~/clips/dance2_subject1.csv, start_s: 10, end_s: 40}
    - {csv: ~/clips/dance_pexels_gmr.csv, speed: 0.9, blend_s: 1.5}
    - {csv: ..., fps: 25}  # source fps if not 30

Outputs:
  <out>.csv          same layout as the inputs (pos 3, quat xyzw 4, joints)
  <out>.seams.json   {"seams_s": [...], "window_s": 0.5, "segments": [...]}
                     seams = centre of every transition, robot timeline

How a transition is made (kept deliberately simple and predictable):
  * each clip is re-anchored so its first frame starts where the previous
    piece ended: same root x/y and same heading (yaw); height is untouched,
  * then N = blend_s * fps NEW frames are inserted between the two: joints and
    root position follow a minimum-jerk (quintic) ease, the root orientation a
    slerp with the same ease. Nothing is overlapped, so both clips are played
    in full and their foot contacts are not mixed.

Smarter transitions (opt-in, 2026-12-11; default output is unchanged):

  match: {search_s: 2.0}   # routine-wide, or per clip (applies to the join
                           # INTO that clip). Picks the exit frame in the last
                           # search_s of the previous clip and the entry frame in
                           # the first search_s of this clip that minimise
                           #   w_q*|dq| + w_v*|dqdot| + w_z*|dz| + w_g*|dgravity|
                           #   + w_rv*|droot vel (heading frame)| + w_cut*cut_s
                           #   + w_s*joint speed at the join
                           # (joint pose, joint velocity, pelvis height, pelvis
                           # roll/pitch, root velocity). Material outside the
                           # chosen frames is dropped. Weights: match.weights.
  blend_s: auto            # blend length from the pose gap: the min-jerk peak
                           # speed 1.875*gap/T stays <= blend_v_peak (rad/s,
                           # default 3.0), clamped to [blend_min_s, blend_max_s]
                           # (default 0.6 .. 2.0 s)
  blend: hermite           # quintic Hermite that matches BOTH clips' joint +
                           # root velocities at the seam (default: minjerk,
                           # which brings every joint to rest in the middle)

  Each join's choice is written to <out>.seams.json under "matches".
  UNTESTED on a trained policy: only the reference-side seam metrics
  (--compare) were checked.

Interface for other tools (e.g. Prince's keyframe/blend tool): any CSV in the
layout above plus a `<name>.seams.json` with at least "seams_s" works with
new_clip.sh (it picks the sidecar up automatically).

numpy + scipy + pyyaml only (runs on Windows/CPU).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, _REPO)
from robots import robot_config  # pylint: disable=g-import-not-at-top,wrong-import-position

SEAM_WINDOW_S = 0.5

# ---------------------------------------------------------------------------
# 1) Small math helpers.
# ---------------------------------------------------------------------------


def min_jerk(n: int) -> np.ndarray:
  """n easing weights strictly between 0 and 1 (endpoints excluded).

  10 t^3 - 15 t^4 + 6 t^5 has zero velocity AND acceleration at both ends, so
  the blend does not add a velocity step at the seam.
  """
  t = np.arange(1, n + 1) / (n + 1)
  return 10 * t**3 - 15 * t**4 + 6 * t**5


def yaw_of(quat_xyzw: np.ndarray) -> float:
  return float(Rotation.from_quat(quat_xyzw).as_euler("ZYX")[0])


def resample(m: np.ndarray, src_fps: float, speed: float,
             out_fps: float) -> np.ndarray:
  """Time-warps (speed < 1 = slower) and resamples to out_fps.

  Position/joints: linear interpolation. Orientation: slerp.
  """
  n = m.shape[0]
  t_src = np.arange(n) / (src_fps * speed)          # robot-timeline seconds
  dur = t_src[-1]
  t_out = np.arange(int(np.floor(dur * out_fps)) + 1) / out_fps
  out = np.empty((t_out.size, m.shape[1]))
  for c in list(range(0, 3)) + list(range(7, m.shape[1])):
    out[:, c] = np.interp(t_out, t_src, m[:, c])
  out[:, 3:7] = Slerp(t_src, Rotation.from_quat(m[:, 3:7]))(t_out).as_quat()
  return out


def reanchor(m: np.ndarray, xy: np.ndarray, yaw: float) -> np.ndarray:
  """Rigidly moves a clip so frame 0 sits at root (xy, yaw); z unchanged."""
  out = m.copy()
  d = yaw - yaw_of(m[0, 3:7])
  rz = Rotation.from_euler("z", d)
  rel = m[:, 0:3] - np.array([m[0, 0], m[0, 1], 0.0])
  out[:, 0:3] = rz.apply(rel) + np.array([xy[0], xy[1], 0.0])
  out[:, 3:7] = (rz * Rotation.from_quat(m[:, 3:7])).as_quat()
  return out


def transition(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
  """n frames strictly between frame a and frame b (min-jerk eased)."""
  if n <= 0:
    return np.zeros((0, a.size))
  w = min_jerk(n)
  out = a[None, :] + w[:, None] * (b - a)[None, :]
  key = Rotation.from_quat(np.stack([a[3:7], b[3:7]]))
  out[:, 3:7] = Slerp([0.0, 1.0], key)(w).as_quat()
  return out


def end_vel(m: np.ndarray, fps: float, at_end: bool, k: int = 3) -> np.ndarray:
  """Mean per-second velocity of all columns over k frames at one end.

  Averaging over k frames because retargeted clips jitter frame to frame.
  Quaternion columns are returned too but not used.
  """
  k = max(1, min(k, m.shape[0] - 1))
  seg = m[-(k + 1):] if at_end else m[:k + 1]
  return (seg[-1] - seg[0]) / k * fps


def hermite_transition(a: np.ndarray, b: np.ndarray, va: np.ndarray,
                       vb: np.ndarray, n: int, fps: float) -> np.ndarray:
  """n frames between a and b on a quintic Hermite (pos + velocity matched).

  Boundary: position a/b, velocity va/vb (per second), acceleration 0. Joints
  and root position use it; the root orientation keeps the eased slerp.
  """
  if n <= 0:
    return np.zeros((0, a.size))
  T = (n + 1) / fps
  s = np.arange(1, n + 1) / (n + 1)
  h0 = 1 - 10 * s**3 + 15 * s**4 - 6 * s**5
  h1 = s - 6 * s**3 + 8 * s**4 - 3 * s**5
  h4 = -4 * s**3 + 7 * s**4 - 3 * s**5
  h5 = 10 * s**3 - 15 * s**4 + 6 * s**5
  out = (h0[:, None] * a + h1[:, None] * T * va + h4[:, None] * T * vb
         + h5[:, None] * b)
  key = Rotation.from_quat(np.stack([a[3:7], b[3:7]]))
  out[:, 3:7] = Slerp([0.0, 1.0], key)(min_jerk(n)).as_quat()
  return out


def auto_blend_n(a: np.ndarray, b: np.ndarray, fps: float,
                 opts: dict) -> int:
  """Blend frames so the min-jerk peak joint speed stays <= blend_v_peak."""
  v_peak = float(opts.get("blend_v_peak", 3.0))        # rad/s
  z_peak = float(opts.get("blend_z_peak", 0.5))        # m/s pelvis height
  gap_q = float(np.max(np.abs(b[7:] - a[7:])))
  gap_z = abs(float(b[2] - a[2]))
  t = max(1.875 * gap_q / v_peak, 1.875 * gap_z / z_peak)
  t = float(np.clip(t, float(opts.get("blend_min_s", 0.6)),
                    float(opts.get("blend_max_s", 2.0))))
  return int(round(t * fps))


# Weights of the transition cost; every term is roughly "1 = clearly different".
MATCH_WEIGHTS = {
    "q": 1.0,      # per rad of mean |joint pose difference|
    "v": 0.25,     # per rad/s of mean |joint velocity difference|
    "z": 5.0,      # per m of pelvis height difference
    "g": 2.0,      # per unit of body-frame gravity vector difference (tilt)
    "rv": 0.5,     # per m/s of root velocity difference (heading frame)
    "cut": 0.02,   # per second of material thrown away
    "s": 0.1,      # per rad/s of mean joint speed at the join (prefer calm
                   # frames: a fast join is hard to track even if matched)
}


def _features(m: np.ndarray, fps: float) -> dict:
  """Per-frame features that do not depend on world x/y/yaw."""
  r = Rotation.from_quat(m[:, 3:7])
  grav_b = r.inv().apply(np.array([0.0, 0.0, -1.0]))           # tilt
  yaw = r.as_euler("ZYX")[:, 0]
  v_w = np.gradient(m[:, 0:3], 1.0 / fps, axis=0)
  c, s_ = np.cos(-yaw), np.sin(-yaw)                             # world->heading
  v_h = np.stack([c * v_w[:, 0] - s_ * v_w[:, 1],
                  s_ * v_w[:, 0] + c * v_w[:, 1], v_w[:, 2]], axis=1)
  return {"q": m[:, 7:], "qd": np.gradient(m[:, 7:], 1.0 / fps, axis=0),
          "z": m[:, 2], "g": grav_b, "rv": v_h}


def match_cost(A: np.ndarray, B: np.ndarray, fps: float,
               w: dict | None = None) -> np.ndarray:
  """Cost of jumping from frame i of A to frame j of B -> [len(A), len(B)].

  The `cut` term is NOT included (it depends on where A/B sit in the clip).
  """
  w = {**MATCH_WEIGHTS, **(w or {})}
  fa, fb = _features(A, fps), _features(B, fps)
  def d(key, p=1):
    x, y = fa[key], fb[key]
    if x.ndim == 1:
      return np.abs(x[:, None] - y[None, :])
    diff = np.abs(x[:, None, :] - y[None, :, :])
    return diff.mean(-1) if p == 1 else np.linalg.norm(x[:, None] - y[None], axis=-1)
  calm = (np.abs(fa["qd"]).mean(1)[:, None] + np.abs(fb["qd"]).mean(1)[None, :]) / 2
  return (w["q"] * d("q") + w["v"] * d("qd") + w["z"] * d("z")
          + w["g"] * d("g", 2) + w["rv"] * d("rv", 2) + w["s"] * calm)


def best_cut(A: np.ndarray, B: np.ndarray, fps: float, search_s: float,
             w: dict | None = None) -> dict:
  """Best (exit frame of A, entry frame of B) within the search windows.

  Returns indices into A and B plus the cost there and at the naive join
  (last frame of A -> first frame of B), so the gain is visible.
  """
  w = {**MATCH_WEIGHTS, **(w or {})}
  n = max(1, int(round(search_s * fps)))
  na, nb = min(n, A.shape[0] - 1), min(n, B.shape[0] - 1)
  ta, hb = A[-na:], B[:nb]
  c = match_cost(ta, hb, fps, w)
  # seconds thrown away: tail of A after exit + head of B before entry
  cut = ((na - 1 - np.arange(na))[:, None] + np.arange(nb)[None, :]) / fps
  total = c + w["cut"] * cut
  i, j = np.unravel_index(int(np.argmin(total)), total.shape)
  return {"exit_frame": int(A.shape[0] - na + i), "entry_frame": int(j),
          "cost": round(float(c[i, j]), 4),
          "cost_naive": round(float(c[-1, 0]), 4),
          "cut_s": round(float(cut[i, j]), 3)}


def stance_frame(cfg: robot_config.RobotConfig, xy: np.ndarray,
                 yaw: float) -> np.ndarray:
  """Default stance (Playground keyframe) at root (xy, yaw)."""
  f = np.zeros(cfg.csv_num_cols)
  f[0:2] = xy
  f[2] = float(cfg.raw["standing_root_height_m"])
  f[3:7] = Rotation.from_euler("z", yaw).as_quat()
  f[7:] = cfg.default_joint_pos
  return f


# ---------------------------------------------------------------------------
# 2) The chain.
# ---------------------------------------------------------------------------


def build(routine: dict, base_dir: str = ".") -> tuple[np.ndarray, dict]:
  """Returns (motion array, seams sidecar dict)."""
  cfg = robot_config.load(routine.get("csv_robot", "g1_29"))
  fps = float(routine.get("fps", cfg.csv_input_fps))
  if abs(fps - cfg.csv_input_fps) > 1e-9:
    # new_clip.sh/prep_motion read every CSV at the robot's csv_input_fps and
    # eval/seams.py maps seams with that rate: a 50 fps routine would train
    # 1.67x slow and score the wrong seconds, with no error anywhere.
    raise ValueError(f"routine fps {fps:g} != {cfg.csv_input_fps:g}, the rate"
                     " pipeline/new_clip.sh assumes for every CSV. Leave `fps` out"
                     " (inputs are resampled; per-clip source rates go in clips[].fps)")
  hold_n = int(round(float(routine.get("stance_hold_s", 1.0)) * fps))
  st_blend_n = int(round(float(routine.get("stance_blend_s", 1.5)) * fps))

  pieces: list[np.ndarray] = []
  seams: list[float] = []
  segments: list[dict] = []
  n_frames = 0  # frames emitted so far

  def emit(x: np.ndarray) -> None:
    nonlocal n_frames
    pieces.append(x)
    n_frames += x.shape[0]

  blends: list[list[float]] = []   # [first, last] inserted frame, seconds

  def emit_transition(a: np.ndarray, b: np.ndarray, n: int) -> None:
    # Seam time = centre of the inserted frames (frame index -> seconds).
    seams.append((n_frames + n / 2.0) / fps)
    blends.append([n_frames / fps, (n_frames + max(n, 1) - 1) / fps])
    emit(transition(a, b, n))

  clips = routine["clips"]
  if not clips:
    raise ValueError("routine has no clips")
  blend_mode = routine.get("blend", "minjerk")
  if blend_mode not in ("minjerk", "hermite"):
    raise ValueError(f"blend must be minjerk or hermite, got {blend_mode}")

  # 1) load + slice + resample every clip
  ms, paths = [], []
  for c in clips:
    path = os.path.expanduser(c["csv"])
    if not os.path.isabs(path):
      path = os.path.join(base_dir, path)
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    if raw.shape[1] != cfg.csv_num_cols:
      raise ValueError(f"{path}: {raw.shape[1]} columns, expected "
                       f"{cfg.csv_num_cols} for {cfg.name}")
    src_fps = float(c.get("fps", 30))
    a = int(round(float(c.get("start_s", 0)) * src_fps))
    b = c.get("end_s")
    b = raw.shape[0] if b is None else int(round(float(b) * src_fps))
    ms.append(resample(raw[a:b], src_fps, float(c.get("speed", 1.0)), fps))
    paths.append(path)

  # 2) opt-in: choose exit/entry frames by pose/velocity similarity
  matches = []
  head_cut = [0] * len(ms)   # frames dropped at the start of each clip
  for k in range(1, len(ms)):
    mopt = clips[k].get("match", routine.get("match"))
    if not mopt:
      continue
    mopt = {} if mopt is True else dict(mopt)
    r = best_cut(ms[k - 1], ms[k], fps, float(mopt.get("search_s", 2.0)),
                 mopt.get("weights"))
    ms[k - 1] = ms[k - 1][:r["exit_frame"] + 1]
    ms[k] = ms[k][r["entry_frame"]:]
    head_cut[k] = r["entry_frame"]
    r["into"] = os.path.basename(paths[k])
    r["index"] = k
    matches.append(r)

  def blend_frames(c: dict, a: np.ndarray, b: np.ndarray) -> int:
    bs = c.get("blend_s", routine.get("blend_s", 1.0))
    if str(bs).lower() == "auto":
      return auto_blend_n(a, b, fps, {**routine, **c})
    return int(round(float(bs) * fps))

  # 3) emit: stance -> clip -> blend -> clip ... (same as before)
  last, last_v = None, None
  for k, (c, m) in enumerate(zip(clips, ms)):
    path = paths[k]
    if last is None:
      # Start: stance at the clip's own start position/heading, hold, blend in.
      xy, yaw = m[0, 0:2].copy(), yaw_of(m[0, 3:7])
      st = stance_frame(cfg, xy, yaw)
      emit(np.repeat(st[None], hold_n, axis=0))
      emit_transition(st, m[0], st_blend_n)
    else:
      m = reanchor(m, last[0:2], yaw_of(last[3:7]))
      n = blend_frames(c, last, m[0])
      if blend_mode == "hermite":
        seams.append((n_frames + n / 2.0) / fps)
        blends.append([n_frames / fps, (n_frames + max(n, 1) - 1) / fps])
        emit(hermite_transition(last, m[0], last_v, end_vel(m, fps, False),
                                n, fps))
      else:
        emit_transition(last, m[0], n)
    seg = {"name": os.path.basename(path), "start_s": n_frames / fps,
           "end_s": (n_frames + m.shape[0]) / fps}
    if matches:
      seg["src_frames_dropped_head"] = head_cut[k]
    segments.append(seg)
    emit(m)
    last, last_v = m[-1], end_vel(m, fps, True)

  # End: blend back to stance where the routine finished, then hold.
  st = stance_frame(cfg, last[0:2], yaw_of(last[3:7]))
  emit_transition(last, st, st_blend_n)
  emit(np.repeat(st[None], hold_n, axis=0))

  motion = np.concatenate(pieces, axis=0)
  side = {"seams_s": [round(s, 4) for s in seams], "window_s": SEAM_WINDOW_S,
          "fps": fps, "duration_s": motion.shape[0] / fps,
          "csv_robot": cfg.name, "segments": segments}
  side["blends_s"] = [[round(x, 4) for x in b] for b in blends]
  if matches:
    side["matches"] = matches
  if blend_mode != "minjerk":
    side["blend"] = blend_mode
  return motion, side


def seam_metrics(motion: np.ndarray, side: dict) -> list[dict]:
  """Reference-side continuity of every inserted blend (+-2 frames so the two
  joins are included): peak joint speed, peak joint acceleration, peak root
  speed. Clip content outside the blend is not ours, so it is not scored.
  No policy needed."""
  fps = float(side["fps"])
  qd = np.gradient(motion[:, 7:], 1.0 / fps, axis=0)
  qdd = np.gradient(qd, 1.0 / fps, axis=0)
  rv = np.linalg.norm(np.gradient(motion[:, 0:3], 1.0 / fps, axis=0), axis=1)
  out = []
  for t, (b0, b1) in zip(side["seams_s"], side["blends_s"]):
    sl = slice(max(0, int(round(b0 * fps)) - 2),
               min(len(motion), int(round(b1 * fps)) + 3))
    out.append({"seam_s": t,
                "qd_peak": round(float(np.abs(qd[sl]).max()), 2),
                "qdd_peak": round(float(np.abs(qdd[sl]).max()), 1),
                "root_v_peak": round(float(rv[sl].max()), 3),
                "blend_s": round(b1 - b0 + 1.0 / fps, 2)})
  return out


def main(argv: list[str] | None = None) -> None:
  import yaml  # pylint: disable=g-import-not-at-top
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("routine", help="routine YAML")
  ap.add_argument("--out", required=True, help="output CSV path")
  ap.add_argument("--compare", action="store_true",
                  help="also build the routine with match/auto/hermite removed"
                       " and print reference-side seam metrics for both")
  a = ap.parse_args(argv)
  with open(a.routine, encoding="utf-8") as f:
    routine = yaml.safe_load(f)
  motion, side = build(routine, os.path.dirname(os.path.abspath(a.routine)))
  os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
  np.savetxt(a.out, motion, delimiter=",", fmt="%.6f")
  side_path = os.path.splitext(a.out)[0] + ".seams.json"
  with open(side_path, "w", encoding="utf-8") as f:
    json.dump(side, f, indent=2)
  print(f"wrote {a.out} ({motion.shape[0]} frames, {side['duration_s']:.1f} s)"
        f" and {side_path} (seams at {side['seams_s']})")
  if a.compare:
    base = {k: v for k, v in routine.items() if k not in ("match", "blend")}
    if str(base.get("blend_s", "")).lower() == "auto":
      base["blend_s"] = 1.0
    base["clips"] = [{k: v for k, v in c.items() if k != "match"
                      and not (k == "blend_s" and str(v).lower() == "auto")}
                     for c in routine["clips"]]
    m0, s0 = build(base, os.path.dirname(os.path.abspath(a.routine)))
    print("seam s (fixed/new) | fixed: blend qd_peak qdd_peak root_v"
          " | new: blend qd_peak qdd_peak root_v")
    for x, y in zip(seam_metrics(m0, s0), seam_metrics(motion, side)):
      print(f"{x['seam_s']:6.1f}/{y['seam_s']:6.1f}      | {x['blend_s']:4.2f} {x['qd_peak']:6.2f}"
            f" {x['qdd_peak']:8.1f} {x['root_v_peak']:6.3f} | {y['blend_s']:4.2f}"
            f" {y['qd_peak']:6.2f} {y['qdd_peak']:8.1f}"
            f" {y['root_v_peak']:6.3f}")
    for r in side.get("matches", []):
      print(f"  join -> {r['into']}: cost {r['cost_naive']} -> {r['cost']},"
            f" cut {r['cut_s']} s")


if __name__ == "__main__":
  main()
