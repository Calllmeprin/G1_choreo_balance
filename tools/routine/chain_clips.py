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
  def_blend_s = float(routine.get("blend_s", 1.0))

  pieces: list[np.ndarray] = []
  seams: list[float] = []
  segments: list[dict] = []
  n_frames = 0  # frames emitted so far

  def emit(x: np.ndarray) -> None:
    nonlocal n_frames
    pieces.append(x)
    n_frames += x.shape[0]

  def emit_transition(a: np.ndarray, b: np.ndarray, n: int) -> None:
    # Seam time = centre of the inserted frames (frame index -> seconds).
    seams.append((n_frames + n / 2.0) / fps)
    emit(transition(a, b, n))

  clips = routine["clips"]
  if not clips:
    raise ValueError("routine has no clips")
  last = None
  for k, c in enumerate(clips):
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
    m = resample(raw[a:b], src_fps, float(c.get("speed", 1.0)), fps)

    if last is None:
      # Start: stance at the clip's own start position/heading, hold, blend in.
      xy, yaw = m[0, 0:2].copy(), yaw_of(m[0, 3:7])
      st = stance_frame(cfg, xy, yaw)
      emit(np.repeat(st[None], hold_n, axis=0))
      emit_transition(st, m[0], st_blend_n)
    else:
      m = reanchor(m, last[0:2], yaw_of(last[3:7]))
      emit_transition(last, m[0],
                      int(round(float(c.get("blend_s", def_blend_s)) * fps)))
    segments.append({"name": os.path.basename(path), "start_s": n_frames / fps,
                     "end_s": (n_frames + m.shape[0]) / fps})
    emit(m)
    last = m[-1]

  # End: blend back to stance where the routine finished, then hold.
  st = stance_frame(cfg, last[0:2], yaw_of(last[3:7]))
  emit_transition(last, st, st_blend_n)
  emit(np.repeat(st[None], hold_n, axis=0))

  motion = np.concatenate(pieces, axis=0)
  side = {"seams_s": [round(s, 4) for s in seams], "window_s": SEAM_WINDOW_S,
          "fps": fps, "duration_s": motion.shape[0] / fps,
          "csv_robot": cfg.name, "segments": segments}
  return motion, side


def main(argv: list[str] | None = None) -> None:
  import yaml  # pylint: disable=g-import-not-at-top
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("routine", help="routine YAML")
  ap.add_argument("--out", required=True, help="output CSV path")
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


if __name__ == "__main__":
  main()
