"""Unit tests for motion_clean, smart chaining, testset pushes, multiclip.

CPU, numpy/scipy/pyyaml only (MuJoCo replaced by a fake model):
  python -m pytest -q tools/test_motion_prep.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools", "routine"))
sys.path.insert(0, os.path.join(REPO, "tools", "multiclip"))
import chain_clips  # pylint: disable=wrong-import-position
from robots import robot_config  # pylint: disable=wrong-import-position
from tools.motion_clean import clean_motion as cm  # pylint: disable=wrong-import-position
from tools.testset import build_testset  # pylint: disable=wrong-import-position

CFG = robot_config.load("g1_29")
NJ = CFG.nj


class FakeModel:
  """Model without MuJoCo: +-2 rad ranges, feet = root x/y at z 0.05."""

  def __init__(self):
    self.cfg = CFG
    self.xml = "fake"
    self.lo, self.hi = -2.0 * np.ones(NJ), 2.0 * np.ones(NJ)

  def feet_pos(self, m):
    f = np.zeros((len(m), 2, 3))
    f[:, :, 0:2] = m[:, None, 0:2]
    f[:, :, 2] = 0.05
    return f


def stand(n=300):
  m = np.zeros((n, 7 + NJ))
  m[:, 2] = 0.76
  m[:, 6] = 1.0                       # quat xyzw identity
  m[:, 7:] = CFG.default_joint_pos
  return m


def test_clean_detects_and_fixes_range_speed_slide():
  m = stand()
  m[100, 7] = 2.5                     # past the stop + a speed spike
  m[:, 0] = np.arange(len(m)) * 0.02  # root (and feet) skate 0.6 m/s
  rep = cm.analyze(m, 30.0, FakeModel(), cm.Thresholds())
  assert {"joint_range", "joint_speed", "foot_slide"} <= set(rep["flags"])
  out, r = cm.clean(m, 30.0, FakeModel(), cm.Thresholds(),
                    ["smooth", "speed", "limits", "slide"])
  assert "joint_range" not in r["after"]["flags"]
  assert "joint_speed" not in r["after"]["flags"]
  assert np.ptp(out[:, 0]) < 0.05    # skating removed (feet pinned)


def test_clean_trim_keeps_longest_window_without_tilt():
  m = stand(600)
  m[200:210, 3:7] = [np.sin(0.5), 0, 0, np.cos(0.5)]   # 57 deg roll
  out, r = cm.clean(m, 30.0, FakeModel(), cm.Thresholds(), ["trim"])
  assert r["before"]["hard_flags"] == ["tilted_root"]
  assert not r["after"]["hard_flags"]
  assert len(out) > 350               # the 390-frame tail, minus padding


def test_hermite_matches_velocity_and_ends():
  a, b = np.zeros(7 + NJ), np.ones(7 + NJ)
  a[6] = b[6] = 1.0
  b[3:6] = 0.0
  va, vb = np.full(7 + NJ, 0.5), np.full(7 + NJ, -0.5)
  x = chain_clips.hermite_transition(a, b, va, vb, 29, 30.0)
  # first inserted step moves ~ va * dt away from a
  assert abs((x[0, 7] - a[7]) - 0.5 / 30) < 0.01
  assert abs((b[7] - x[-1, 7]) - (-0.5) / 30) < 0.01


def test_best_cut_finds_identical_pose():
  A, B = stand(120), stand(120)
  rng = np.random.default_rng(0)
  A[:, 7:] += rng.normal(0, 0.3, (120, NJ))
  B[:, 7:] += rng.normal(0, 0.3, (120, NJ))
  B[10, 7:] = A[100, 7:]              # a perfect match somewhere
  r = chain_clips.best_cut(A, B, 30.0, 2.0, {"v": 0, "s": 0, "cut": 0})
  assert (r["exit_frame"], r["entry_frame"]) == (100, 10)
  assert r["cost"] < r["cost_naive"]


def test_routine_default_unchanged_and_smart_runs(tmp_path):
  m = stand(150)
  m[:, 7:] += 0.2 * np.sin(np.arange(150) / 10.0)[:, None]
  p = tmp_path / "c.csv"
  np.savetxt(p, m, delimiter=",")
  base = {"clips": [{"csv": str(p)}, {"csv": str(p)}]}
  m0, s0 = chain_clips.build(base, str(tmp_path))
  assert "matches" not in s0 and len(s0["blends_s"]) == 3
  smart = {**base, "blend_s": "auto", "blend": "hermite", "match": {"search_s": 1.0}}
  m1, s1 = chain_clips.build(smart, str(tmp_path))
  assert len(s1["matches"]) == 1 and s1["blend"] == "hermite"
  assert np.all(np.isfinite(m1))


def test_testset_push_resolution():
  m = stand(300)
  m[150, 10] = 1.0                    # fastest frame
  case = {"id": "x", "pushes": [{"at": 2.0, "dir": "left"},
                                {"at": "fastest", "dir": "yaw", "scale": 2},
                                {"at": "seams", "dir": "fwd"}]}
  s = build_testset.resolve_pushes(case, m, {"seams_s": [1.0, 7.0]})
  assert [r[0] for r in s] == [1.0, 2.0, 5.0, 7.0]
  assert s[1][2] == 0.5 and s[2][6] == pytest.approx(1.56)


def test_multiclip_estimate_monotone():
  import build_dataset  # pylint: disable=import-outside-toplevel
  e1 = build_dataset.estimate(200, "g1_23", False)
  e2 = build_dataset.estimate(600, "g1_23", False)
  ew = build_dataset.estimate(600, "g1_23", True)
  assert e2["iters"][0] > e1["iters"][0] > 0
  assert ew["iters"][0] < e2["iters"][0]
