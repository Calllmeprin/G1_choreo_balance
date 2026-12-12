"""Tests for keyframes.py: curve maths, spec errors, output format, FK, gate consumption."""
import os
import sys

import numpy as np
import pytest
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
BUNDLE = os.environ.get("SAFETY_TEST_BUNDLE", os.path.join(REPO, "runs", "mjcf", "g1_23_mjcf"))
XML = os.path.join(BUNDLE, "g1_23_scene.xml")
PROFILE = os.path.join(REPO, "robots", "profiles", "g1_23.yaml")
from tools.safety import keyframes as kf  # pylint: disable=wrong-import-position

SPEC = {"keyframes": [
    {"t": 1.0, "pose": {"left_shoulder_pitch_joint": -1.5}, "hold": 0.5},
    {"t": 3.0, "pose": {"left_shoulder_pitch_joint": 0.2}, "root": {"x": 0.1, "yaw_deg": 30}},
    {"t": 4.0, "root": {"yaw_deg": 0}}], "return_to_default_s": 1.0}


def test_pchip_hits_keys_and_never_overshoots():
  t = np.array([0.0, 1.0, 2.0, 3.5, 4.0])
  y = np.array([[0.0], [1.0], [1.0], [3.0], [-1.0]])
  tt = np.linspace(0, 4, 801)
  v = kf.sample(t, y, tt, "pchip")[:, 0]
  assert np.allclose(kf.sample(t, y, t, "pchip"), y)
  assert np.abs(kf.sample(t, y, t, "smoothstep") - y).max() < 1e-12
  assert v.max() <= 3.0 + 1e-9 and v.min() >= -1.0 - 1e-9
  seg = (tt >= 1.0) & (tt <= 2.0)
  assert np.allclose(v[seg], 1.0)            # flat between equal keys: no wobble
  assert kf.sample(t, y, np.array([-1.0, 9.0]), "pchip").ravel().tolist() == [0.0, -1.0]  # held outside


def test_smoothstep_has_zero_velocity_at_keys():
  t = np.array([0.0, 1.0, 2.0])
  y = np.array([[0.0], [1.0], [0.0]])
  e = 1e-4
  d = kf.sample(t, y, np.array([1.0 - e, 1.0 + e]), "smoothstep").ravel()
  assert abs(d[1] - d[0]) < 1e-6


def test_two_keys_and_one_key():
  t = np.array([0.0, 2.0])
  y = np.array([[0.0], [2.0]])
  assert np.allclose(kf.sample(t, y, np.array([1.0]), "pchip"), 1.0)
  assert np.allclose(kf.sample(t[:1], y[:1], np.array([0.0, 5.0]), "pchip"), 0.0)


pytestmark_bundle = pytest.mark.skipif(not os.path.exists(XML), reason="no sim2sim bundle")


@pytest.fixture(name="rig", scope="module")
def fixture_rig():
  if not os.path.exists(XML):
    pytest.skip("no bundle")
  pytest.importorskip("mujoco")
  from tools.safety import motion_tools as mt  # pylint: disable=g-import-not-at-top
  with open(PROFILE, encoding="utf-8") as f:
    prof = yaml.safe_load(f)
  return mt.Rig(XML, prof, 30)


def test_spec_errors(rig):
  bad = [
      ({"keyframes": []}, "no keyframes"),
      ({"keyframes": [{"t": 1, "pose": {"nope_joint": 0}}]}, "unknown joint"),
      ({"keyframes": [{"t": 1, "pose": {"left_knee_joint": 9.0}}]}, "outside the limit"),
      ({"keyframes": [{"t": 2}, {"t": 1}]}, "increase"),
      ({"keyframes": [{"t": 1, "root": {"z": 1}}]}, "unknown root"),
      ({"interp": "linear", "keyframes": [{"t": 1}]}, "interp"),
  ]
  for spec, msg in bad:
    with pytest.raises(ValueError, match=msg):
      kf.parse_spec(spec, rig)


def test_build_format_fk_and_csv(rig):
  from tools.safety import motion_tools as mt  # pylint: disable=g-import-not-at-top
  clip, csv, key = kf.build(SPEC, rig)
  assert key["t"][0] == 0.0 and abs(key["t"][-1] - 5.0) < 1e-9
  assert clip["joint_pos"].shape == (251, 23) and float(clip["fps"][0]) == 50.0
  assert csv.shape == (151, 30)                      # 30 fps, 7 + 23 columns
  # first frame is the default stance, last frame too
  assert np.allclose(clip["joint_pos"][0], rig.default) and np.allclose(clip["joint_pos"][-1], rig.default)
  assert abs(clip["body_pos_w"][0, 0, 2] - 0.76) < 1e-6
  # feet stay on the floor: lowest foot origin = standing height in every frame
  fz = clip["body_pos_w"][:, rig.feet, 2].min(axis=1)
  assert np.abs(fz - rig.default_foot_z).max() < 1e-9
  # joints pass through the keyframe values
  j = rig.prof["joints"].index("left_shoulder_pitch_joint")
  assert abs(clip["joint_pos"][50, j] + 1.5) < 1e-9 and abs(clip["joint_pos"][75, j] + 1.5) < 1e-9
  # csv quaternion is xyzw with unit norm and yaw 30 deg at t=3 s (frame 90)
  q = csv[90, 3:7]
  assert abs(np.linalg.norm(q) - 1) < 1e-9 and abs(2 * np.arcsin(q[2]) - np.deg2rad(30)) < 1e-6
  # independent check of the stored velocities
  assert np.allclose(clip["joint_vel"][1:-1], (clip["joint_pos"][2:] - clip["joint_pos"][:-2]) / 0.04)
  # csv joints equal the curve at 30 fps (frame 30 = 1.0 s)
  assert abs(csv[30, 7 + j] + 1.5) < 1e-9
  assert mt.lint_clip(rig, clip, collisions=False)["ok"]


def test_cli_build_and_blend(rig, tmp_path):
  spec = tmp_path / "p.yaml"
  spec.write_text(yaml.safe_dump(SPEC))
  base = ["--robot-profile", PROFILE, "--train-xml", XML, "--n-bodies", "30"]
  assert kf.main(["build", str(spec), *base, "--out", str(tmp_path / "o")]) == 0
  assert sorted(os.listdir(tmp_path / "o")) == ["ref.csv", "ref.npz", "report.json"]
  a = str(tmp_path / "o" / "ref.npz")
  assert kf.main(["blend", a, a, "--blend-s", "1.0", *base, "--out", str(tmp_path / "b" / "x.npz")]) == 0
  from tools.safety import motion_tools as mt  # pylint: disable=g-import-not-at-top
  c = mt.load_clip(str(tmp_path / "b" / "x.npz"), 23)
  assert abs(mt.duration_s(c) - (5.0 + 5.0 + 1.0)) < 0.05


def test_gate_runs_on_keyframe_clips(rig):
  """Standing still and a gentle arm raise must be survived by the dance policy; big swings are not
  tested (a policy trained on one dance can fall on them: that is information, not a tool fault)."""
  pytest.importorskip("onnxruntime")
  onnx_path = os.path.join(BUNDLE, "policy.onnx")
  if not os.path.exists(onnx_path):
    pytest.skip("no policy")
  from tools.safety import config, sim  # pylint: disable=g-import-not-at-top
  session = sim.make_session(onnx_path)
  terms = sim.pick_obs_terms(rig.prof, session.get_inputs()[0].shape[1])
  gentle = {"keyframes": [
      {"t": 1.5, "pose": {"left_shoulder_pitch_joint": -0.3, "right_shoulder_pitch_joint": -0.3}},
      {"t": 4.0, "pose": {"left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2}}]}
  for spec in ({"keyframes": [{"t": 6.0}]}, gentle):
    clip, _, _ = kf.build(spec, rig)
    assets = sim.Assets(rig.prof, XML, None, clip, onnx_path, terms, sim.train_body_names(XML))
    log = sim.rollout(assets, config.load_config(), "x", {}, 0, session, 5.0)
    assert not log.fell and log.steps_done >= 199
