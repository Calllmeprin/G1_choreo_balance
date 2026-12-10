"""Prepare a new G1 reference clip for training: trim, slow down, lint, convert.

Why this exists
---------------
On competition day the first failure mode is not the RL, it is the clip:
a segment where the actor lies on the floor, a spin that is too fast, or a
clip shorter than the episode. Training on such a clip wastes an hour before
you notice. This script checks the clip in seconds, BEFORE any GPU time.

Input format (same as the LAFAN1 G1 retargeted CSVs we already use):
    one row per frame at --input_fps (30 by default)
    cols 0:3   root (pelvis) position, world frame, metres
    cols 3:7   root quaternion, xyzw
    cols 7:36  29 G1 joint angles (rad), in g1 device JOINT_NAMES order

Pipeline:
    1. slice [start_s, end_s) of the source clip
    2. lint the slice on the *time-warped* timeline (what the robot will see)
    3. write the trimmed CSV
    4. call MuJoCo Playground's own csv_to_npz with input_fps = fps * speed,
       which is exactly a time-warp (speed < 1 -> slower motion)

Example:
    ~/mujoco_playground/.venv/bin/python pipeline/prep_motion.py \
        --input_csv=dance2_subject3.csv --out_dir=runs/dance2 \
        --start_s=0 --end_s=20 --speed=0.9

Only `numpy` and `scipy` are needed for steps 1-3 (unit-testable on any CPU);
step 4 needs the MuJoCo Playground venv. Use --lint_only to skip step 4.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Constants: CSV layout and lint thresholds.
# ---------------------------------------------------------------------------

NUM_JOINTS = 29          # Unitree G1 (29-DoF) as in g1 device JOINT_NAMES.
NUM_COLS = 7 + NUM_JOINTS  # pos(3) + quat xyzw(4) + joints(29) = 36.

# Thresholds are deliberately conservative "look at this" flags, not hard
# physical limits. G1 pelvis height is ~0.76 m when standing with bent knees
# (KNEES_BENT_ROOT_POS in the device file); a deep squat is ~0.5 m.
@dataclasses.dataclass(frozen=True)
class LintThresholds:
  min_root_height_m: float = 0.45   # below this: lying / falling / kneeling
  max_tilt_deg: float = 45.0        # pelvis tilt away from upright
  max_joint_vel: float = 20.0       # rad/s, after time-warp
  max_root_ang_vel: float = 6.0     # rad/s, after time-warp (fast spins)
  max_root_lin_vel: float = 3.0     # m/s, after time-warp (runs / jumps)
  min_duration_s: float = 2.0       # shorter clips give too few samples


# ---------------------------------------------------------------------------
# Step 1: load + slice.
# ---------------------------------------------------------------------------


def load_csv(path: str) -> np.ndarray:
  """Loads the motion CSV and checks the column count."""
  motion = np.loadtxt(path, delimiter=",", ndmin=2)
  if motion.shape[1] != NUM_COLS:
    raise ValueError(
        f"{path}: expected {NUM_COLS} columns (pos3 + quat4 + {NUM_JOINTS}"
        f" joints), got {motion.shape[1]}. Is this a G1-retargeted CSV?"
    )
  return motion


def slice_clip(
    motion: np.ndarray, fps: float, start_s: float, end_s: float | None
) -> np.ndarray:
  """Returns rows in [start_s, end_s) of the SOURCE clip (before time-warp)."""
  start = max(0, int(round(start_s * fps)))
  end = motion.shape[0] if end_s is None else min(
      motion.shape[0], int(round(end_s * fps))
  )
  if end - start < 2:
    raise ValueError(f"Slice [{start_s}, {end_s}) s has fewer than 2 frames.")
  return motion[start:end]


# ---------------------------------------------------------------------------
# Step 2: lint. Everything is computed on the warped timeline, because that is
# the speed the policy has to reproduce.
# ---------------------------------------------------------------------------


def _quat_xyzw_to_tilt_deg(q: np.ndarray) -> np.ndarray:
  """Angle between the body z-axis and world z-axis, per frame (degrees).

  For a unit quaternion (x, y, z, w) the world-z component of the rotated
  body z-axis is 1 - 2(x^2 + y^2). No scipy needed.
  """
  q = q / np.linalg.norm(q, axis=1, keepdims=True)
  cos_tilt = 1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2)
  return np.degrees(np.arccos(np.clip(cos_tilt, -1.0, 1.0)))


def _pad(x: np.ndarray) -> np.ndarray:
  """Repeats the first value so a per-interval signal has one value per frame."""
  return np.concatenate([x[:1], x])


def _root_ang_vel(q: np.ndarray, dt: float) -> np.ndarray:
  """|angular velocity| of the root from consecutive quaternions (rad/s)."""
  q = q / np.linalg.norm(q, axis=1, keepdims=True)
  # Relative rotation angle between frames: 2 * acos(|<q_t, q_t+1>|).
  dots = np.abs(np.sum(q[1:] * q[:-1], axis=1)).clip(0.0, 1.0)
  return _pad(2.0 * np.arccos(dots) / dt)  # same length as the clip


def _segments(mask: np.ndarray, dt: float) -> list[tuple[float, float]]:
  """Converts a boolean per-frame mask into [(t_start, t_end), ...] seconds."""
  segs, start = [], None
  for i, m in enumerate(mask):
    if m and start is None:
      start = i
    elif not m and start is not None:
      segs.append((round(start * dt, 2), round(i * dt, 2)))
      start = None
  if start is not None:
    segs.append((round(start * dt, 2), round(len(mask) * dt, 2)))
  return segs


def lint_clip(
    motion: np.ndarray,
    fps: float,
    speed: float,
    th: LintThresholds = LintThresholds(),
) -> dict:
  """Returns a JSON-able report. `report["ok"]` is False if anything is flagged.

  Times in the report are on the WARPED timeline (seconds the robot sees).
  """
  dt = 1.0 / (fps * speed)  # warped frame period
  pos, quat, joints = motion[:, :3], motion[:, 3:7], motion[:, 7:]

  # Per-frame signals.
  height = pos[:, 2]
  tilt = _quat_xyzw_to_tilt_deg(quat)
  # Forward differences, not np.gradient: a central difference averages over
  # two intervals and hides frame-to-frame jitter (1,0,1,0 -> 0), which is
  # exactly the retargeting glitch we want to catch.
  jvel = _pad(np.abs(np.diff(joints, axis=0)).max(axis=1) / dt)
  lvel = _pad(np.linalg.norm(np.diff(pos, axis=0), axis=1) / dt)
  avel = _root_ang_vel(quat, dt)

  checks = {
      "low_root": (height < th.min_root_height_m, float(height.min())),
      "tilted_root": (tilt > th.max_tilt_deg, float(tilt.max())),
      "fast_joint": (jvel > th.max_joint_vel, float(jvel.max())),
      "fast_root_spin": (avel > th.max_root_ang_vel, float(avel.max())),
      "fast_root_move": (lvel > th.max_root_lin_vel, float(lvel.max())),
  }
  # Time (warped seconds) of each signal's worst frame. The thresholds only
  # catch data glitches (a pelvis on the floor, a 40 rad/s retargeting spike).
  # A merely HARD segment (large bow, fast arms) passes them by design, so the
  # report also prints where each peak is, for a human to compare with where
  # training episodes actually fail.
  worst_at = {
      "low_root": int(np.argmin(height)),
      "tilted_root": int(np.argmax(tilt)),
      "fast_joint": int(np.argmax(jvel)),
      "fast_root_spin": int(np.argmax(avel)),
      "fast_root_move": int(np.argmax(lvel)),
  }
  duration = (motion.shape[0] - 1) * dt
  report = {
      "frames": int(motion.shape[0]),
      "duration_s": round(duration, 3),
      "speed": speed,
      "flags": {},
      "worst": {k: round(v, 3) for k, (_, v) in checks.items()},
      "worst_at_s": {k: round(i * dt, 2) for k, i in worst_at.items()},
  }
  for name, (mask, _) in checks.items():
    segs = _segments(mask, dt)
    if segs:
      report["flags"][name] = segs
  if duration < th.min_duration_s:
    report["flags"]["too_short"] = [(0.0, round(duration, 2))]
  report["ok"] = not report["flags"]
  return report


# ---------------------------------------------------------------------------
# Step 3 + 4: write trimmed CSV, convert with the Playground's own converter.
# ---------------------------------------------------------------------------


def convert_to_npz(csv_path: str, npz_path: str, input_fps: float) -> None:
  """Runs mujoco_playground's csv_to_npz in THIS interpreter's venv.

  input_fps = source_fps * speed is the time-warp: the converter believes the
  clip was recorded at that rate and resamples it to 50 fps (the control rate).
  """
  cmd = [
      sys.executable, "-m",
      "mujoco_playground.tasks.whole_body.tracking.csv_to_npz",
      f"--input_csv={csv_path}",
      f"--output_npz={npz_path}",
      f"--input_fps={input_fps}",
      "--output_fps=50",
  ]
  subprocess.run(cmd, check=True)


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--input_csv", required=True)
  p.add_argument("--out_dir", required=True)
  p.add_argument("--input_fps", type=float, default=30.0)
  p.add_argument("--start_s", type=float, default=0.0)
  p.add_argument("--end_s", type=float, default=None)
  p.add_argument("--speed", type=float, default=1.0,
                 help="<1 slows the clip down (easier to track).")
  p.add_argument("--lint_only", action="store_true")
  p.add_argument("--force", action="store_true",
                 help="Convert even if lint flags something.")
  args = p.parse_args(argv)

  if not 0.2 <= args.speed <= 2.0:
    p.error("--speed outside [0.2, 2.0] is almost certainly a typo.")

  # 1) Load + slice.
  motion = slice_clip(
      load_csv(args.input_csv), args.input_fps, args.start_s, args.end_s
  )

  # 2) Lint and save the report next to the outputs.
  os.makedirs(args.out_dir, exist_ok=True)
  report = lint_clip(motion, args.input_fps, args.speed)
  report["source"] = os.path.abspath(args.input_csv)
  report["slice_s"] = [args.start_s, args.end_s]
  with open(os.path.join(args.out_dir, "lint.json"), "w") as f:
    json.dump(report, f, indent=2)
  print(json.dumps(report, indent=2))

  if not report["ok"]:
    print("\n[prep_motion] LINT FLAGS ABOVE. Times are on the warped timeline."
          " Trim with --start_s/--end_s, or slow down with --speed, or pass"
          " --force if you have looked at it.", file=sys.stderr)
    if not args.force and not args.lint_only:
      return 2  # distinct exit code so the shell pipeline can stop here
  if args.lint_only:
    return 0

  # 3) Trimmed CSV, then 4) NPZ via the official converter.
  csv_out = os.path.join(args.out_dir, "ref.csv")
  np.savetxt(csv_out, motion, delimiter=",", fmt="%.6f")
  convert_to_npz(csv_out, os.path.join(args.out_dir, "ref.npz"),
                 args.input_fps * args.speed)
  return 0


if __name__ == "__main__":
  sys.exit(main())
