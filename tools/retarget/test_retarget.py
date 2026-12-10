"""Tests for tools/retarget (pytest). The IK tests need the exported MJCFs
(runs/mjcf/, made by robot_ik.mjcf_path via the Playground) and skip otherwise."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

from pipeline import prep_motion  # noqa: E402
from robots import robot_config  # noqa: E402


def _playground_root_scale(m, k):
  """Copy of the Playground's csv_to_npz root scaling."""
  m = m.copy()
  m[:, :2] = m[0, :2] + k * (m[:, :2] - m[0, :2])
  m[:, 2] *= k
  return m


def test_undo_root_scale_roundtrip():
  rng = np.random.default_rng(0)
  m = rng.normal(size=(20, 31))
  k = robot_config.load("r1").csv_root_scale
  assert abs(k - 0.7426 / 0.7919) < 1e-5
  back = _playground_root_scale(prep_motion.undo_playground_root_scale(m, k), k)
  np.testing.assert_allclose(back, m, atol=1e-12)
  assert robot_config.load("g1_23").csv_root_scale == 1.0


def _have_mjcf():
  try:
    import mujoco  # noqa: F401
  except ImportError:
    return False
  root = os.environ.get("RETARGET_MJCF_DIR") or os.path.join(REPO, "runs", "mjcf")
  return all(os.path.exists(os.path.join(root, f"{r}_mjcf", f"{r}_scene.xml"))
             for r in ("g1_29", "g1_23", "r1"))


def _waist_clip(n=30):
  """G1-29 standing clip that bends the waist forward 0.4 rad and rolls 0.2."""
  cfg = robot_config.load("g1_29")
  m = np.zeros((n, cfg.csv_num_cols))
  m[:, 2] = 0.76
  m[:, 6] = 1.0
  m[:, 7:] = cfg.default_joint_pos
  s = np.linspace(0, 1, n)
  m[:, 7 + cfg.joint_names.index("waist_pitch_joint")] = 0.4 * s
  m[:, 7 + cfg.joint_names.index("waist_roll_joint")] = 0.2 * s
  return m


@pytest.mark.skipif(not _have_mjcf(), reason="exported MJCFs not found")
@pytest.mark.parametrize("robot", ["g1_23", "r1"])
def test_ik_recovers_torso_that_drop_loses(robot, tmp_path):
  import compare
  import robot_ik
  src = _waist_clip()
  out, _ = robot_ik.retarget(src, robot, verbose=False)
  assert out.shape == (len(src), robot_config.load(robot).csv_num_cols)
  np.savetxt(tmp_path / "src.csv", src, delimiter=",")
  np.savetxt(tmp_path / "ik.csv", out, delimiter=",")
  r = compare.compare(robot, str(tmp_path / "src.csv"), str(tmp_path / "ik.csv"))
  assert r["drop"]["torso_deg_max"] > 20      # 0.4 rad pitch + 0.2 roll lost
  assert r["ik"]["torso_deg_max"] < 1.0
  assert r["ik"]["lim_frac"] == 0.0
  assert r["ik"]["sole_mm"] < 5.0             # feet stay on the floor
