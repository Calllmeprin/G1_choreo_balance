"""Tests for tools/kit15 on SYNTHETIC data only (no organizer files exist yet).

  python -m pytest tools/kit15/test_kit15.py -q
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
import interface_to_kit as i2k  # noqa: E402
import make_mock_kit  # noqa: E402
import mock_runner  # noqa: E402
import ref_json_to_csv as r2c  # noqa: E402
from robots import robot_config  # noqa: E402

ROBOT = robot_config.load("g1_23")
NAMES = list(ROBOT.joint_names)
T = 40


def truth():
  """Ground-truth motion: joints = default + smooth sine, root walks in +x at 0.79 m, yaw 30 deg."""
  t = np.arange(T) / 30.0
  jp = np.tile(np.asarray(ROBOT.default_joint_pos), (T, 1)) + 0.3 * np.sin(2 * math.pi * 0.7 * t)[:, None] * np.linspace(0.2, 1, 23)
  pos = np.stack([0.1 * t, 0 * t, 0.79 + 0 * t], 1)
  yaw = math.radians(30)
  q_wxyz = np.tile([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)], (T, 1))
  return t, jp, pos, q_wxyz


def check_equal(csv, jp, pos, q_wxyz, atol=1e-6):
  assert csv.shape == (T, 7 + 23)
  np.testing.assert_allclose(csv[:, :3], pos, atol=atol)
  np.testing.assert_allclose(csv[:, 3:7], q_wxyz[:, [1, 2, 3, 0]], atol=atol)   # xyzw out
  np.testing.assert_allclose(csv[:, 7:], jp, atol=atol)


def test_layout_A_dict_joints_shuffled_names_and_suffix():
  t, jp, pos, q = truth()
  perm = np.random.default_rng(1).permutation(23)
  short = [NAMES[i].replace("_joint", "") for i in perm]       # other order, no _joint suffix
  doc = {"fps": 30, "frames": [{"t": float(t[i]), "root_pos": pos[i].tolist(), "root_quat": q[i].tolist(),
                                "joint_pos": {short[k]: float(jp[i, perm[k]]) for k in range(23)}} for i in range(T)]}
  csv, fps, log = r2c.convert(doc, "g1_23")
  check_equal(csv, jp, pos, q)
  assert fps == 30 and not log.warns


def test_layout_B_columns_with_xyzw_and_degrees_and_mm():
  t, jp, pos, q = truth()
  doc = {"frame_rate": 60, "angle_unit": "degrees", "joint_names": NAMES, "joint_positions": np.rad2deg(jp).tolist(),
         "base_position": (pos * 1000).tolist(), "base_orientation": q[:, [1, 2, 3, 0]].tolist()}
  csv, fps, log = r2c.convert(doc, "g1_23", quat_order="xyzw")
  check_equal(csv, jp, pos, q, atol=1e-5)
  assert fps == 60
  assert any("position unit mm" in a for a in log.assumed)


def test_degrees_autodetected_without_hint():
  t, jp, pos, q = truth()
  big = jp * 40            # peak > 7 can only be degrees
  doc = {"fps": 30, "joint_names": NAMES, "joint_pos": big.tolist(), "root_pos": pos.tolist(), "root_quat": q.tolist()}
  csv, _, log = r2c.convert(doc, "g1_23")
  np.testing.assert_allclose(csv[:, 7:], np.deg2rad(big), atol=1e-6)
  assert any("deg" in a for a in log.assumed)


def test_layout_C_flat_rows_qpos_like_with_timestamps_ms():
  t, jp, pos, q = truth()
  rows = np.concatenate([t[:, None] * 1000, pos, q[:, [1, 2, 3, 0]], jp], 1)
  csv, fps, log = r2c.convert({"frames": rows.tolist()}, "g1_23", flat_layout="time+root7+joints", quat_order="xyzw")
  check_equal(csv, jp, pos, q)
  assert abs(fps - 30) < 1e-6 and any("milliseconds" in a for a in log.assumed)


def test_layout_D_joint_objects_and_packed_root():
  t, jp, pos, q = truth()
  doc = {"fps": 30, "frames": [{"root": pos[i].tolist() + q[i, [1, 2, 3, 0]].tolist(),
                                "joints": [{"name": NAMES[k], "position": float(jp[i, k])} for k in range(23)]}
                               for i in range(T)]}
  csv, _, _ = r2c.convert(doc, "g1_23", quat_order="xyzw")
  check_equal(csv, jp, pos, q)


def test_yup_file_is_rotated_to_zup():
  t, jp, pos, q = truth()
  yup = np.stack([pos[:, 0], pos[:, 2], -pos[:, 1]], 1)       # inverse of (x,-z,y): (x,y,z)->(x,z,-y)
  s = math.sqrt(0.5)
  # world rotation +90 deg about x maps yup->zup; inverse rotation applied to the quats
  qinv = r2c._quat_mul(np.tile([s, -s, 0, 0], (T, 1)), q)
  doc = {"fps": 30, "joint_names": NAMES, "joint_pos": jp.tolist(), "root_pos": yup.tolist(), "root_quat": qinv.tolist()}
  csv, _, log = r2c.convert(doc, "g1_23", up_axis="y", quat_order="wxyz")
  check_equal(csv, jp, pos, q, atol=1e-6)


def test_missing_and_extra_joints_are_reported_not_silent():
  t, jp, pos, q = truth()
  names = NAMES[:-2] + ["waist_pitch_joint"]               # lacks 2 wrist/shoulder-ish, has an extra
  doc = {"fps": 30, "joint_names": names, "joint_pos": np.c_[jp[:, :-2], jp[:, :1]].tolist(),
         "root_pos": pos.tolist(), "root_quat": q.tolist()}
  csv, _, log = r2c.convert(doc, "g1_23")
  assert any("lacks" in w for w in log.warns) and any("DROPPED" in w for w in log.warns)
  np.testing.assert_allclose(csv[:, 7 + 21:], np.tile(ROBOT.default_joint_pos[21:], (T, 1)))   # default filled
  with pytest.raises(r2c.ConvertError):
    r2c.convert(doc, "g1_23", fill_missing=False)


def test_29_columns_without_names_map_via_g1_29_order():
  g29 = robot_config.load("g1_29")
  rng = np.random.default_rng(2)
  jp29 = rng.uniform(-0.3, 0.3, (T, 29))
  doc = {"fps": 30, "joint_pos": jp29.tolist(), "root_pos": [[0, 0, 0.79]] * T, "root_quat": [[1, 0, 0, 0]] * T}
  csv, _, log = r2c.convert(doc, "g1_23")
  for k, n in enumerate(NAMES):
    np.testing.assert_allclose(csv[:, 7 + k], jp29[:, g29.joint_names.index(n)], atol=1e-9)
  assert any("g1_29" in w for w in log.warns)


def test_no_root_no_fps_no_names_are_loud():
  t, jp, pos, q = truth()
  csv, fps, log = r2c.convert({"joint_pos": jp.tolist()}, "g1_23")
  txt = " ".join(log.warns)
  assert "NO JOINT NAMES" in txt and "FABRICATED" in txt.upper() and "fps not found" in txt and fps == 30
  np.testing.assert_allclose(csv[:, 7:], jp)


def test_bad_inputs_raise_with_hint():
  with pytest.raises(r2c.ConvertError, match="joint"):
    r2c.convert({"frames": [{"x": 1}, {"x": 2}]}, "g1_23")
  with pytest.raises(r2c.ConvertError):
    r2c.convert({"fps": 30, "joint_pos": [[float("nan")] * 23] * 5}, "g1_23")
  with pytest.raises(r2c.ConvertError):
    r2c.convert({"joint_names": NAMES[:5], "joint_pos": [[0.0] * 23] * 5}, "g1_23")


def test_field_override_and_quat_sign_continuity():
  t, jp, pos, q = truth()
  qq = q.copy()
  qq[10:] *= -1                                             # sign flips are legal for quaternions
  doc = {"fps": 30, "joint_names": NAMES, "dof_xyz": jp.tolist(), "root_pos": pos.tolist(), "root_quat": qq.tolist()}
  with pytest.raises(r2c.ConvertError):
    r2c.convert(doc, "g1_23")
  csv, _, _ = r2c.convert(doc, "g1_23", overrides={"joint_pos": "dof_xyz"})
  check_equal(csv, jp, pos, q)


def test_cli_roundtrip_and_inspect(tmp_path):
  mk = tmp_path / "mk"
  make_mock_kit.main(["--out", str(mk)])
  out = tmp_path / "ref.csv"
  env = {**os.environ}
  r = subprocess.run([sys.executable, os.path.join(HERE, "ref_json_to_csv.py"), "--in", str(mk / "reference-R1.json"),
                      "--out", str(out), "--robot", "g1_23", "--strict"], capture_output=True, text=True, env=env)
  assert r.returncode == 0, r.stderr + r.stdout
  arr = np.loadtxt(out, delimiter=",")
  assert arr.shape == (600, 30)
  r = subprocess.run([sys.executable, os.path.join(HERE, "ref_json_to_csv.py"), "--in", str(mk / "reference-R1.json"),
                      "--inspect"], capture_output=True, text=True)
  assert "frames: list[600]" in r.stdout


@pytest.mark.parametrize("variant", ["phase80", "flat"])
def test_interface_to_kit_mock_80(tmp_path, variant):
  mk = tmp_path / "mk"
  make_mock_kit.main(["--out", str(mk), "--variant", variant])
  doc = json.load(open(mk / "interface.json"))
  kit, src, gaps = i2k.build_kit(doc, None, None)
  assert kit["our_robot"] == "g1_23" and kit["num_joints"] == 23
  assert kit["action"]["dim"] == 23 and kit["action"]["scale"] == 0.25 and kit["action"]["type"] in (
      "joint_position_offset", None)
  assert sum(t["dim"] for t in kit["observations"]) == 80
  assert kit["control_hz"] == 50 and kit["onnx"]["opset"] == 18
  rc = i2k.main(["--in", str(mk / "interface.json"), "--out", str(tmp_path / "kit.yaml")])
  assert rc == 1                                        # honest: an unmappable term => not clean
  assert "motion_phase" in (tmp_path / "kit.yaml.report.md").read_text()   # the real gap must be reported
  assert (tmp_path / "kit.yaml.dryrun.yaml").exists()
  assert "DRY RUN ONLY" in (tmp_path / "kit.yaml.dryrun.yaml").read_text()


def test_interface_fully_mappable_is_clean(tmp_path):
  """An 80-wide interface made only of terms we have: exit 0 and a plan."""
  names, dflt = NAMES, [float(x) for x in ROBOT.default_joint_pos]
  doc = {"robot": {"actuated_joints": names, "default_joint_pos": dict(zip(names, dflt))},
         "control": {"policy_hz": 50}, "action": {"shape": [1, 23], "scale": 0.25, "type": "position_offset"},
         "observation": {"terms": [{"name": "base_ang_vel", "dim": 3}, {"name": "projected_gravity", "dim": 3},
                                   {"name": "joint_pos", "dim": 23}, {"name": "joint_vel", "dim": 23},
                                   {"name": "last_action", "dim": 23}, {"name": "base_quat", "dim": 4},
                                   {"name": "base_lin_vel", "dim": 3}]},
         "onnx": {"opset": 18}}
  (tmp_path / "i.json").write_text(json.dumps(doc))
  assert i2k.main(["--in", str(tmp_path / "i.json"), "--out", str(tmp_path / "k.yaml")]) == 0


def test_mock_runner_structural(tmp_path):
  mk = tmp_path / "mk"
  make_mock_kit.main(["--out", str(mk)])
  res = mock_runner.run(str(mk / "interface.json"), str(mk / "policy_random.onnx"), str(mk / "reference-R1.json"), None, 50)
  assert res["mock"] is True and res["status"] == "structural_ok", res["checks"]
  assert res["score"] is None and res["reference_frames"] == 600
  # wrong width -> FAIL
  import onnx
  m = onnx.load(str(mk / "policy_random.onnx"))
  make_mock_kit.random_onnx(str(tmp_path / "w.onnx"), n_in=130)
  res = mock_runner.run(str(mk / "interface.json"), str(tmp_path / "w.onnx"), None, None, 5)
  assert res["status"] == "fail" and any(c["check"] == "width" and c["status"] == "FAIL" for c in res["checks"])
  del m


def test_mock_runner_cli_writes_marked_score(tmp_path):
  mk = tmp_path / "mk"
  make_mock_kit.main(["--out", str(mk)])
  r = subprocess.run([sys.executable, os.path.join(HERE, "mock_runner.py"), "--interface", str(mk / "interface.json"),
                      "--onnx", str(mk / "policy_random.onnx"), "--reference", str(mk / "reference-R1.json"),
                      "--out", str(tmp_path / "o"), "--steps", "20"], capture_output=True, text=True)
  assert r.returncode == 0, r.stdout + r.stderr
  s = json.load(open(tmp_path / "o" / "score.json"))
  assert s["mock"] is True and "MOCK" in open(tmp_path / "o" / "evaluator.log").read()
