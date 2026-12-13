"""Unit tests for the simulator-free parts of the pipeline (numpy only).

  python -m pytest pipeline/test_pipeline_logic.py -v

Runs on Prince's Windows/CPU machine with no MuJoCo installed.
"""

import csv
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prep_motion  # pylint: disable=g-import-not-at-top,wrong-import-position
import summarize_run  # pylint: disable=g-import-not-at-top,wrong-import-position

FPS = 30.0


def standing_clip(seconds: float = 5.0) -> np.ndarray:
  """A clip that should pass every check: upright, still, pelvis at 0.78 m."""
  n = int(seconds * FPS)
  m = np.zeros((n, prep_motion.NUM_COLS))
  m[:, 2] = 0.78        # pelvis height
  m[:, 6] = 1.0         # quaternion xyzw = identity
  return m


# --- prep_motion: loading and slicing --------------------------------------


def test_load_rejects_wrong_width(tmp_path):
  bad = tmp_path / "bad.csv"
  np.savetxt(bad, np.zeros((10, 30)), delimiter=",")
  with pytest.raises(ValueError, match="36 columns"):
    prep_motion.load_csv(str(bad))


def test_slice_uses_source_seconds():
  m = standing_clip(10.0)
  assert prep_motion.slice_clip(m, FPS, 2.0, 4.0).shape[0] == 60


# --- prep_motion: lint ------------------------------------------------------


def test_clean_clip_passes():
  report = prep_motion.lint_clip(standing_clip(), FPS, speed=1.0)
  assert report["ok"], report["flags"]


def test_fall_segment_is_located():
  m = standing_clip(5.0)
  m[60:90, 2] = 0.2   # "lying on the floor" from 2.0 s to 3.0 s
  report = prep_motion.lint_clip(m, FPS, speed=1.0)
  assert not report["ok"]
  assert report["flags"]["low_root"] == [(2.0, 3.0)]


def test_tilt_detected():
  m = standing_clip(3.0)
  # 90 deg about x: xyzw = (sin45, 0, 0, cos45) -> tilt = 90 deg.
  m[30:40, 3:7] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
  report = prep_motion.lint_clip(m, FPS, speed=1.0)
  assert "tilted_root" in report["flags"]


def test_slowing_down_removes_fast_joint_flag():
  m = standing_clip(4.0)
  # One joint jitters 1 rad between frames over 1 s: 30 rad/s at speed 1.0.
  # (A central difference would read this as ~0 rad/s; the lint must not.)
  m[30:60:2, 10] = 1.0
  assert "fast_joint" in prep_motion.lint_clip(m, FPS, 1.0)["flags"]
  # Even at speed 0.5 it is 15 rad/s -> below the 20 rad/s threshold.
  assert "fast_joint" not in prep_motion.lint_clip(m, FPS, 0.5)["flags"]


def test_worst_frame_time_reported():
  m = standing_clip(5.0)
  m[90, 2] = 0.2  # lowest pelvis at frame 90 = 3.0 s at 30 fps
  report = prep_motion.lint_clip(m, FPS, speed=1.0)
  assert report["worst_at_s"]["low_root"] == 3.0
  # Slowing to 0.5x doubles the warped time of the same frame.
  assert prep_motion.lint_clip(m, FPS, 0.5)["worst_at_s"]["low_root"] == 6.0


def test_warped_duration():
  m = standing_clip(10.0)  # 300 frames -> 299 intervals
  assert prep_motion.lint_clip(m, FPS, 0.5)["duration_s"] == pytest.approx(
      299 / 15.0, abs=1e-3)


def test_too_short_flag():
  assert "too_short" in prep_motion.lint_clip(standing_clip(1.0), FPS, 1.0)["flags"]


def test_cli_lint_only_exit_codes(tmp_path):
  good, bad = tmp_path / "good.csv", tmp_path / "bad.csv"
  np.savetxt(good, standing_clip(), delimiter=",")
  m = standing_clip()
  m[30:60, 2] = 0.1
  np.savetxt(bad, m, delimiter=",")
  out = str(tmp_path / "out")
  assert prep_motion.main([f"--input_csv={good}", f"--out_dir={out}", "--lint_only"]) == 0
  # --lint_only never blocks, but the full run must stop on flags (exit 2).
  assert prep_motion.main([f"--input_csv={bad}", f"--out_dir={out}"]) == 2


# --- summarize_run -----------------------------------------------------------


def test_summarize_run(tmp_path):
  path = tmp_path / "results.csv"
  rows = [
      {"push_scale": "0.0", "survival_rate": "1.0", "bench/err_body_pos": "0.03", "bench/err_anchor_pos": "0.05"},
      {"push_scale": "1.0", "survival_rate": "0.95", "bench/err_body_pos": "0.04", "bench/err_anchor_pos": "0.1"},
      {"push_scale": "2.0", "survival_rate": "0.5", "bench/err_body_pos": "nan", "bench/err_anchor_pos": "nan"},
  ]
  with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  assert summarize_run.summarize(str(path)) == "1.000,0.950,0.500,0.0400,0.1000"
  assert len(summarize_run.HEADER.split(",")) == 5
