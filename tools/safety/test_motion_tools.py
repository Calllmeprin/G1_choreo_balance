"""Tests for motion_tools.py / motion_set.py.

  SAFETY_TEST_BUNDLE=<g1_23_mjcf dir> python -m pytest tools/safety/test_motion_tools.py -v

Checks are written independently of the code under test: forward kinematics
runs on a fresh MuJoCo model (not stage._FK), geometry is compared in the
pelvis frame (invariant to the rigid move chain() applies), and the ONNX
policy is run through the real gate on an edited clip that must equal the
original.
"""

import os
import sys

import numpy as np
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools"))

mujoco = pytest.importorskip("mujoco")
from tools.safety import motion_tools as mt  # pylint: disable=wrong-import-position

BUNDLE = os.environ.get("SAFETY_TEST_BUNDLE", os.path.join(REPO, "runs", "mjcf", "g1_23_mjcf"))
XML = os.path.join(BUNDLE, "g1_23_scene.xml")
REF = os.path.join(BUNDLE, "ref.npz")
PROFILE = os.path.join(REPO, "robots", "profiles", "g1_23.yaml")

pytestmark = pytest.mark.skipif(not (os.path.exists(XML) and os.path.exists(REF)),
                                reason=f"no sim2sim bundle at {BUNDLE}")


@pytest.fixture(name="env", scope="module")
def fixture_env():
  with open(PROFILE, encoding="utf-8") as f:
    prof = yaml.safe_load(f)
  dance = mt.load_clip(REF, len(prof["joints"]))
  rig = mt.Rig(XML, prof, dance["body_pos_w"].shape[1])
  return rig, dance, prof


def _independent_fk(prof, frames_root_pos, frames_root_quat, frames_jp, n_bodies):
  """Body positions from a fresh model, as a cross-check of Rig.fk."""
  m = mujoco.MjModel.from_xml_path(XML)
  d = mujoco.MjData(m)
  qadr = [m.jnt_qposadr[m.joint(j).id] for j in prof["joints"]]
  out = []
  for p, q, jp in zip(frames_root_pos, frames_root_quat, frames_jp):
    d.qpos[:] = m.qpos0
    d.qpos[0:3], d.qpos[3:7] = p, q
    d.qpos[qadr] = jp
    mujoco.mj_kinematics(m, d)
    out.append(d.xpos[1:1 + n_bodies].copy())
  return np.array(out)


def _in_pelvis_frame(clip):
  """Every body's position expressed in the pelvis frame [T, B, 3]."""
  rel = clip["body_pos_w"] - clip["body_pos_w"][:, :1]
  q = np.broadcast_to(mt.qconj(clip["body_quat_w"][:, :1]), clip["body_quat_w"].shape)
  return mt.qrot(q, rel)


# --------------------------------------------------------------------------
def test_source_clip_matches_independent_fk(env):
  rig, dance, prof = env
  idx = np.arange(0, len(dance["joint_pos"]), 50)
  fk = _independent_fk(prof, dance["body_pos_w"][idx, 0], dance["body_quat_w"][idx, 0],
                       dance["joint_pos"][idx], rig.nb)
  assert np.abs(fk - dance["body_pos_w"][idx]).max() < 1e-9


def test_assemble_reproduces_the_source(env):
  rig, dance, _ = env
  rp, rq, jp = mt.root_of(dance)
  out = mt.assemble(rig, rp, rq, jp)
  for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w"):
    assert np.abs(out[k] - dance[k]).max() < 1e-9, k
  # body velocities differ a little: the source's come from the 30 fps converter
  assert np.median(np.abs(out["body_lin_vel_w"] - dance["body_lin_vel_w"])) < 0.01


def test_identity_edits_reproduce_the_clip(env):
  rig, dance, _ = env
  a, b = mt.slice_clip(rig, dance, 0, 10), mt.slice_clip(rig, dance, 10, None)
  ident = mt.chain(rig, [a, b], blend_s=0.0, align=False)
  assert ident["joint_pos"].shape == dance["joint_pos"].shape
  for k in mt.KEYS:
    assert np.abs(ident[k] - dance[k]).max() < 1e-9, k      # velocities too: restored
  same = mt.time_scale(rig, dance, 1.0)
  assert same["joint_pos"].shape == dance["joint_pos"].shape
  assert np.abs(same["joint_pos"] - dance["joint_pos"]).max() < 1e-12


def test_chain_geometry_and_timing(env):
  rig, dance, _ = env
  c, a, b = (mt.slice_clip(rig, dance, 14, 20), mt.slice_clip(rig, dance, 0, 7),
             mt.slice_clip(rig, dance, 7, 14))
  out = mt.chain(rig, [c, a, b], blend_s=1.5)
  n = 75
  lc, la, lb = (len(x["joint_pos"]) for x in (c, a, b))
  assert len(out["joint_pos"]) == lc + (n - 1) + la + (n - 1) + lb
  # each piece is intact in the pelvis frame and in joint space
  for clip, start in ((c, 0), (a, lc + n - 1), (b, lc + n - 1 + la + n - 1)):
    sl = slice(start, start + len(clip["joint_pos"]))
    assert np.abs(out["joint_pos"][sl] - clip["joint_pos"]).max() < 1e-12
    mine = {"body_pos_w": out["body_pos_w"][sl], "body_quat_w": out["body_quat_w"][sl]}
    assert np.abs(_in_pelvis_frame(mine) - _in_pelvis_frame(clip)).max() < 1e-9
    assert np.abs(out["joint_vel"][sl][1:-1] - clip["joint_vel"][1:-1]).max() < 1e-9
  # pieces meet where the previous one ended (same pelvis xy, same heading)
  for end_idx, start_idx in ((lc - 1, lc - 1 + n), (lc + n - 1 + la - 1, lc + n - 1 + la - 1 + n)):
    e, s = out["body_pos_w"][end_idx, 0], out["body_pos_w"][start_idx, 0]
    assert np.abs(e[:2] - s[:2]).max() < 1e-9
    assert abs(mt.yaw_of(out["body_quat_w"][end_idx, 0]) - mt.yaw_of(out["body_quat_w"][start_idx, 0])) < 1e-9
  # blend frames: joints between the two end poses, no jumps
  blend = out["joint_pos"][lc - 1:lc + n]
  assert np.abs(blend[0] - c["joint_pos"][-1]).max() < 1e-12
  assert np.abs(blend[-1] - a["joint_pos"][0]).max() < 1e-12
  lo = np.minimum(blend[0], blend[-1]) - 1e-9
  hi = np.maximum(blend[0], blend[-1]) + 1e-9
  assert ((blend >= lo) & (blend <= hi)).all()
  assert np.abs(np.diff(blend, axis=0)).max() < 0.06      # <= 3 rad/s here
  # whole clip against an independent FK
  idx = np.arange(0, len(out["joint_pos"]), 23)
  _, prof_env = env[0], env[2]
  fk = _independent_fk(prof_env, out["body_pos_w"][idx, 0], out["body_quat_w"][idx, 0],
                       out["joint_pos"][idx], rig.nb)
  assert np.abs(fk - out["body_pos_w"][idx]).max() < 1e-9


def test_chain_rotates_and_moves_the_next_clip(env):
  rig, dance, _ = env
  a = mt.slice_clip(rig, dance, 0, 5)
  b = mt.slice_clip(rig, dance, 5, 10)
  # turn b by 90 degrees and move it 3 m away first, so the alignment has work to do
  rp, rq, jp = mt.root_of(b)
  r = mt.qz(np.pi / 2)
  rp2 = mt.qrot(np.broadcast_to(r, rp.shape[:-1] + (4,)), rp) + np.array([3.0, 0.0, 0.0])
  rq2 = mt.qmul(np.broadcast_to(r, rq.shape), rq)
  b2 = mt.assemble(rig, rp2, rq2, jp)
  out = mt.chain(rig, [a, b2], blend_s=1.0)
  la, n = len(a["joint_pos"]), 50
  s = la + n - 1
  assert np.abs(out["body_pos_w"][s, 0, :2] - a["body_pos_w"][-1, 0, :2]).max() < 1e-9
  assert abs(mt.yaw_of(out["body_quat_w"][s, 0]) - mt.yaw_of(a["body_quat_w"][-1, 0])) < 1e-9
  # velocities were rotated with the clip: speed unchanged, direction follows the heading
  v_src = np.linalg.norm(b2["body_lin_vel_w"][5:-5, 0], axis=1)
  v_out = np.linalg.norm(out["body_lin_vel_w"][s + 5:s + len(b2["joint_pos"]) - 5, 0], axis=1)
  assert np.abs(v_src - v_out).max() < 1e-9
  assert np.abs(_in_pelvis_frame({"body_pos_w": out["body_pos_w"][s:s + len(b2["joint_pos"])],
                                  "body_quat_w": out["body_quat_w"][s:s + len(b2["joint_pos"])]})
                - _in_pelvis_frame(b2)).max() < 1e-9


def test_time_scale(env):
  rig, dance, _ = env
  src = mt.slice_clip(rig, dance, 0, 10)
  fast = mt.time_scale(rig, src, 1.5)
  assert len(fast["joint_pos"]) == int(np.floor((len(src["joint_pos"]) - 1) / 1.5 + 1e-9)) + 1
  for k in (0, 7, 100, len(fast["joint_pos"]) - 1):                    # linear interpolation
    pos = k * 1.5
    i0 = int(np.floor(pos + 1e-9))
    i1 = min(i0 + 1, len(src["joint_pos"]) - 1)
    want = (1 - (pos - i0)) * src["joint_pos"][i0] + (pos - i0) * src["joint_pos"][i1]
    assert np.abs(fast["joint_pos"][k] - want).max() < 1e-9
  # speed seen by the robot: stored velocities are the position derivative of the NEW clip
  dt = 1.0 / float(fast["fps"][0])
  assert np.abs(fast["joint_vel"] - np.gradient(fast["joint_pos"], dt, axis=0)).max() < 1e-9
  # and the motion really is ~1.5x faster: total joint path length per second
  path = lambda c: np.abs(np.diff(c["joint_pos"], axis=0)).sum() / ((len(c["joint_pos"]) - 1) * (1.0 / float(c["fps"][0])))
  assert 1.35 < path(fast) / path(src) < 1.65
  with pytest.raises(ValueError):
    mt.time_scale(rig, src, 0.0)


def test_lint_catches_bad_clips(env):
  rig, dance, _ = env
  rp, rq, jp = mt.root_of(mt.slice_clip(rig, dance, 0, 4))
  # teleport: shift the second half by 1 m
  bad = mt.assemble(rig, np.concatenate([rp[:100], rp[100:] + [1.0, 0, 0]]), rq, jp)
  assert any("jumps" in f for f in mt.lint_clip(rig, bad, collisions=False)["fails"])
  # joint far past its range
  j2 = jp.copy()
  j2[:, 3] = rig.limits[3, 1] + 0.3
  assert any("past its range" in f for f in
             mt.lint_clip(rig, mt.assemble(rig, rp, rq, j2), collisions=False)["fails"])
  # pelvis through the floor
  low = rp.copy()
  low[:, 2] -= 0.5
  fails = mt.lint_clip(rig, mt.assemble(rig, low, rq, jp), collisions=False)["fails"]
  assert any("pelvis height" in f for f in fails) and any("below the floor" in f for f in fails)
  # corrupted body arrays (do not match FK)
  c = {k: v.copy() for k, v in mt.slice_clip(rig, dance, 0, 4).items()}
  c["body_pos_w"][:, 5] += 0.01
  assert any("forward kinematics" in f for f in mt.lint_clip(rig, c, collisions=False)["fails"])
  c2 = {k: v.copy() for k, v in c.items()}
  c2["joint_vel"][3, 3] = np.nan
  assert not mt.lint_clip(rig, c2, collisions=False)["ok"]
  # a clean clip passes
  assert mt.lint_clip(rig, mt.slice_clip(rig, dance, 0, 4), collisions=False)["ok"]


def test_format_matches_the_source(env, tmp_path):
  rig, dance, _ = env
  out = mt.chain(rig, [mt.slice_clip(rig, dance, 0, 5), mt.slice_clip(rig, dance, 10, 15)], 1.0)
  f = str(tmp_path / "x.npz")
  mt.save_clip(f, out)
  loaded, src = dict(np.load(f)), dict(np.load(REF))
  assert set(loaded) == set(src)
  for k in src:
    assert loaded[k].dtype == src[k].dtype, k
    assert loaded[k].shape[1:] == src[k].shape[1:], k
  assert float(loaded["fps"][0]) == float(src["fps"][0]) == 50.0
  assert np.abs(np.linalg.norm(loaded["body_quat_w"], axis=-1) - 1).max() < 1e-12


def test_motion_set_cli_builds_and_lints(tmp_path):
  sys.path.insert(0, os.path.join(REPO, "tools", "safety"))
  import motion_set  # pylint: disable=g-import-not-at-top
  rc = motion_set.main(["--robot", "g1_23", "--train_xml", XML, "--dance", REF,
                        "--out_dir", str(tmp_path)])
  assert rc == 0
  files = sorted(os.listdir(tmp_path / "g1_23"))
  for want in ("chain_remix.npz", "fast_switch.npz", "fast_x1_5.npz", "long_dance_x5.npz",
               "manifest.json", "manifest.md"):
    assert want in files
  assert os.path.getsize(tmp_path / "g1_23" / "long_dance_x5.npz") > 1e6


def test_gate_gives_identical_results_on_an_identity_edit(env, tmp_path):
  """The whole simulator path (obs terms, terminations) on an edited clip that must equal the source."""
  pytest.importorskip("onnxruntime")
  onnx_path = os.path.join(BUNDLE, "policy.onnx")
  if not os.path.exists(onnx_path):
    pytest.skip("no policy.onnx in the bundle")
  from tools.safety import config, sim  # pylint: disable=g-import-not-at-top
  rig, dance, prof = env
  ident = mt.chain(rig, [mt.slice_clip(rig, dance, 0, 10), mt.slice_clip(rig, dance, 10, None)], 0.0, align=False)
  session = sim.make_session(onnx_path)
  terms = sim.pick_obs_terms(prof, session.get_inputs()[0].shape[1])
  names = sim.train_body_names(XML)
  cfg = config.load_config()
  logs = []
  for clip in (dance, ident):
    assets = sim.Assets(prof, XML, None, clip, onnx_path, terms, names)
    logs.append(sim.rollout(assets, cfg, "x", {"push_scale": 1.0}, 3, session, 6.0))
  a, b = logs
  assert a.fell == b.fell and a.steps_done == b.steps_done
  assert np.abs(np.array(a.torso_err) - np.array(b.torso_err)).max() < 1e-9
  assert np.abs(np.array(a.action) - np.array(b.action)).max() < 1e-9


def test_gate_survives_a_clip_that_starts_mid_motion(env):
  """A slice from the fast part of the dance must not fall at once (start velocity comes from the reference)."""
  pytest.importorskip("onnxruntime")
  onnx_path = os.path.join(BUNDLE, "policy.onnx")
  if not os.path.exists(onnx_path):
    pytest.skip("no policy.onnx in the bundle")
  from tools.safety import config, sim  # pylint: disable=g-import-not-at-top
  rig, dance, prof = env
  if mt.duration_s(dance) < 19.9:
    pytest.skip("short clip")
  clip = mt.slice_clip(rig, dance, 14, 19.5)
  session = sim.make_session(onnx_path)
  terms = sim.pick_obs_terms(prof, session.get_inputs()[0].shape[1])
  names = sim.train_body_names(XML)
  assets = sim.Assets(prof, XML, None, clip, onnx_path, terms, names)
  log = sim.rollout(assets, config.load_config(), "x", {}, 0, session, 3.0)
  assert not log.fell
