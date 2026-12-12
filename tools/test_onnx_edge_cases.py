"""Edge cases of the ONNX I/O adapters (CPU, no simulator). Task f, 11 Dec.

  .venv-tools/bin/python -m pytest tools/test_onnx_edge_cases.py -v

Covers what the organizers' kit could throw at us on 15 Dec, on top of
tools/test_obs_spec.py (rehearsal kits A/B/C):
  - R1 with 26 actions (r1_26: head pitch/yaw), alone and CHAINED with
    tools/adapt_onnx_joints.py (24-joint policy -> 26 interface -> kit layout)
  - stacked history: term-major with a different history per term, both age
    orders; frame-major newest-first; history mixed with history-0 terms
  - quaternions (x,y,z,w) vs (w,x,y,z), and the q / -q sign ambiguity
  - dynamic batch: the adapted file run on batch 5 = row by row
  - compliance of every adapted file (tools/onnx_compliance.py, no spec)
Every check compares the ONNX graph with an INDEPENDENT numpy model of
"physics -> kit vector" and "physics -> our training vector"
(test_obs_spec._build_vectors), not with the plan's own index tables.
"""

import copy
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from robots import obs_spec  # pylint: disable=wrong-import-position
from robots import robot_config  # pylint: disable=wrong-import-position
from test_obs_spec import _build_vectors, _kit_conventions, _random_frame  # pylint: disable=wrong-import-position
from test_tools import _mlp_onnx  # pylint: disable=wrong-import-position

ort = pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")
import onnx_io_adapter  # pylint: disable=wrong-import-position,g-bad-import-order


# ============================================================================
# Kit builders.
# ============================================================================
def _kit(robot_name, terms, *, history=0, layout="term_major", order="oldest_first",
         shuffle_joints=False, action_type="joint_position_offset", batch=1, seed=0):
  """A fake organizer kit for `robot_name` with `terms` = list of obs dicts."""
  robot = robot_config.load(robot_name)
  joints = list(robot.joint_names)
  if shuffle_joints:
    joints = list(np.random.default_rng(seed).permutation(joints))
  spec = {"robot": f"fake {robot_name}", "our_robot": robot_name,
          "num_joints": robot.nj, "joint_order": joints, "control_hz": 50,
          "action": {"dim": robot.nj, "type": action_type},
          "history": history, "history_layout": layout, "history_order": order,
          "observations": copy.deepcopy(terms)}
  if action_type == "joint_position_absolute":
    spec["action"]["scale"] = 1.0
  plan = obs_spec.resolve(spec, robot)
  spec["onnx"] = {"file_name": "policy.onnx",
                  "inputs": [{"name": "kit_obs", "dtype": "float32",
                              "shape": [batch, plan.kit_dim]}],
                  "outputs": [{"name": "kit_act", "dtype": "float32",
                               "shape": [batch, robot.nj]}]}
  return spec, robot


def _sizes(robot):
  nj = robot.nj
  return {"command": 2 * nj, "joint_pos_rel": nj, "joint_vel": nj, "last_action": nj,
          "joint_pos_abs": nj, "ref_joint_pos": nj}


def _default_terms(robot):
  """Our default with-SE actor layout, under organizer-style names."""
  s = _sizes(robot)
  return [{"name": "motion_command", "dim": s["command"]},
          {"name": "anchor_pos", "dim": 3}, {"name": "anchor_ori", "dim": 6},
          {"name": "lin_vel", "dim": 3}, {"name": "gyro", "dim": 3},
          {"name": "dof_pos", "dim": robot.nj}, {"name": "dof_vel", "dim": robot.nj},
          {"name": "prev_action", "dim": robot.nj}]


def _adapted(tmp_path, spec, robot, tag="k"):
  """Fake trained net (training layout) -> adapted kit ONNX. Returns paths + plan."""
  plan = obs_spec.resolve(spec, robot)
  src = _mlp_onnx(tmp_path / f"{tag}_train.onnx", plan.train_dim, robot.nj,
                  batch=spec["onnx"]["inputs"][0]["shape"][0])
  out = str(tmp_path / f"{tag}_kit.onnx")
  err = onnx_io_adapter.adapt_file(src, plan, out)
  assert err < 1e-5
  return src, out, plan


def _check_semantics(src, out, spec, robot, seed=3, n=4):
  """kit ONNX(kit vector) == kit_convention(train ONNX(train vector)), physics-based."""
  s_tr = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
  s_kit = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
  rng = np.random.default_rng(seed)
  k2o, kdef, kscale, atype = _kit_conventions(spec, robot)
  for _ in range(n):
    frames = [_random_frame(rng, robot.nj) for _ in range(8)]
    x_kit, x_tr, _ = _build_vectors(spec, robot, frames)
    a_o = s_tr.run(None, {s_tr.get_inputs()[0].name: x_tr[None].astype(np.float32)})[0][0]
    q_t = np.asarray(robot.default_joint_pos) + np.asarray(robot.action_scale) * a_o
    want = ((q_t - kdef) / kscale if atype == "joint_position_offset" else q_t)[k2o]
    got = s_kit.run(None, {s_kit.get_inputs()[0].name: x_kit[None].astype(np.float32)})[0][0]
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


# ============================================================================
# R1 with 26 actions.
# ============================================================================
def test_r1_26_kit_shuffled_joints_absolute_actions(tmp_path):
  robot = robot_config.load("r1_26")
  assert robot.nj == 26 and "head_yaw_joint" in robot.joint_names[-2:] + robot.joint_names
  spec, robot = _kit("r1_26", _default_terms(robot), shuffle_joints=True,
                     action_type="joint_position_absolute")
  src, out, plan = _adapted(tmp_path, spec, robot)
  assert plan.kit_dim == 145 and len(plan.act_perm) == 26
  _check_semantics(src, out, spec, robot)


def test_r1_policy_chained_to_r1_26_then_kit(tmp_path):
  """24-joint R1 policy -> adapt_onnx_joints (r1_26) -> onnx_io_adapter (kit)."""
  import adapt_onnx_joints  # pylint: disable=g-import-not-at-top
  r1, r26 = robot_config.load("r1"), robot_config.load("r1_26")
  src24 = _mlp_onnx(tmp_path / "r1.onnx", r1.actor_obs_dim(True), r1.nj)
  m = adapt_onnx_joints.adapt(onnx.load(src24), r1, r26, True)
  p26 = str(tmp_path / "r1_26.onnx")
  onnx.save_model(m, p26)
  s26 = ort.InferenceSession(p26, providers=["CPUExecutionProvider"])
  rng = np.random.default_rng(0)
  x = rng.normal(size=(1, r26.actor_obs_dim(True))).astype(np.float32)
  a = s26.run(None, {"obs": x})[0][0]
  head = [r26.joint_names.index(j) for j in r26.joint_names if j not in r1.joint_names]
  assert len(head) == 2 and np.all(a[head] == 0.0)            # head holds default
  # head obs entries must not change anything (policy never saw them)
  idx = adapt_onnx_joints.obs_index_map(r1, r26, True)
  free = np.setdiff1d(np.arange(x.shape[1]), idx)
  assert len(free) == 2 * 2 + 3 * 2                             # command(2 blocks)+3 terms x 2 head joints
  x2 = x.copy()
  x2[0, free] += 100.0
  np.testing.assert_array_equal(s26.run(None, {"obs": x2})[0][0], a)
  # then the kit layout on top (shuffled joints incl. head), exact end to end
  spec, robot = _kit("r1_26", _default_terms(r26), shuffle_joints=True, seed=7)
  plan = obs_spec.resolve(spec, robot)
  assert plan.train_dim == 145
  out = str(tmp_path / "kit.onnx")
  assert onnx_io_adapter.adapt_file(p26, plan, out) < 1e-5
  _check_semantics(p26, out, spec, robot)
  s = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
  k2o = np.array([r26.joint_names.index(j) for j in spec["joint_order"]])
  ak = s.run(None, {"kit_obs": rng.normal(size=(1, 145)).astype(np.float32)})[0][0]
  assert np.all(ak[np.isin(k2o, head)] == 0.0)                  # head still 0 in kit order


def test_r1_26_kit_on_24_joint_policy_is_refused(tmp_path):
  """A 26-joint kit on a 24-joint net must fail loudly, not silently misalign."""
  r26 = robot_config.load("r1_26")
  spec, robot = _kit("r1_26", _default_terms(r26))
  plan = obs_spec.resolve(spec, robot)
  src = _mlp_onnx(tmp_path / "r1.onnx", 135, 24)
  with pytest.raises(ValueError, match="width"):
    onnx_io_adapter.adapt_file(src, plan, str(tmp_path / "o.onnx"))


# ============================================================================
# Stacked history.
# ============================================================================
@pytest.mark.parametrize("order", ["oldest_first", "newest_first"])
def test_term_major_mixed_history(tmp_path, order):
  robot = robot_config.load("g1_23")
  terms = [{"name": "gyro", "dim": 3, "history": 4},
           {"name": "gravity", "dim": 3, "history": 2},
           {"name": "dof_pos", "dim": robot.nj, "history": 1, "scale": 2.0},
           {"name": "dof_vel", "dim": robot.nj, "history": 0, "scale": 0.05},
           {"name": "prev_action", "dim": robot.nj, "history": 3},
           {"name": "motion_command", "dim": 2 * robot.nj}]
  spec, robot = _kit("g1_23", terms, order=order, shuffle_joints=True)
  src, out, plan = _adapted(tmp_path, spec, robot, tag=order)
  assert plan.kit_dim == 3 * 5 + 3 * 3 + 23 * 2 + 23 + 23 * 4 + 46
  _check_semantics(src, out, spec, robot)


def test_frame_major_newest_first_r1_26(tmp_path):
  robot = robot_config.load("r1_26")
  terms = [{"name": "imu_quat", "dim": 4, "quat_order": "xyzw"},
           {"name": "gyro", "dim": 3}, {"name": "qpos", "dim": 26},
           {"name": "qvel", "dim": 26, "scale": 0.1}, {"name": "prev_action", "dim": 26},
           {"name": "motion_command", "dim": 52}, {"name": "anchor_ori", "dim": 6}]
  spec, robot = _kit("r1_26", terms, history=3, layout="frame_major",
                     order="newest_first", shuffle_joints=True,
                     action_type="joint_position_absolute")
  src, out, plan = _adapted(tmp_path, spec, robot)
  assert plan.kit_dim == 4 * (4 + 3 + 26 * 3 + 52 + 6)
  _check_semantics(src, out, spec, robot)


def test_history_layouts_are_not_interchangeable():
  """Same physics, term-major vs frame-major kit vectors differ: a wrong
  history_layout in the kit file would silently scramble the input."""
  robot = robot_config.load("g1_23")
  terms = [{"name": "gyro", "dim": 3}, {"name": "dof_vel", "dim": 23}]
  rng = np.random.default_rng(0)
  frames = [_random_frame(rng, 23) for _ in range(4)]
  a, _ = _kit("g1_23", terms, history=2, layout="term_major")
  b, _ = _kit("g1_23", terms, history=2, layout="frame_major")
  xa, ta, _ = _build_vectors(a, robot, frames)
  xb, tb, _ = _build_vectors(b, robot, frames)
  np.testing.assert_array_equal(ta, tb)                       # same training input
  assert xa.shape == xb.shape and not np.allclose(xa, xb)      # different kit vectors
  pa, pb = obs_spec.resolve(a, robot), obs_spec.resolve(b, robot)
  np.testing.assert_allclose(pa.apply_obs(xa), pb.apply_obs(xb))
  assert not np.allclose(pa.apply_obs(xb), ta)                 # feeding the wrong one breaks


# ============================================================================
# Quaternions.
# ============================================================================
@pytest.mark.parametrize("qo", ["xyzw", "wxyz"])
def test_quat_order(tmp_path, qo):
  robot = robot_config.load("g1_23")
  terms = [{"name": "imu_quat", "dim": 4, "quat_order": qo}, {"name": "gyro", "dim": 3},
           {"name": "dof_pos", "dim": 23}, {"name": "motion_command", "dim": 46}]
  spec, robot = _kit("g1_23", terms)
  src, out, _ = _adapted(tmp_path, spec, robot, tag=qo)
  _check_semantics(src, out, spec, robot)
  plan = obs_spec.resolve(spec, robot)
  q = np.array([0.9, 0.1, -0.3, 0.2])
  q /= np.linalg.norm(q)
  x = np.zeros(plan.kit_dim)
  x[:4] = q[[1, 2, 3, 0]] if qo == "xyzw" else q
  tr = plan.apply_obs(x)
  bq = [n for n, _ in plan.train_terms].index("base_quat")
  off = sum(obs_spec.term_size(n, 23) * (h + 1) for n, h in plan.train_terms[:bq])
  np.testing.assert_allclose(tr[off:off + 4], q)               # back in (w,x,y,z)


def test_quat_sign_is_not_canonicalized():
  """KNOWN GAP (documented, not fixed): our env feeds base_quat with w >= 0
  (robots/obs_spec.py TERMS, tools/safety/sim.py). The adapter only permutes /
  scales, so a kit that sends -q (w < 0, same rotation) reaches the policy as
  -q, which it never saw in training. If the kit does not promise w >= 0, add
  a sign fix (q * sign(w)) in the adapter before deploying a base_quat policy."""
  robot = robot_config.load("g1_23")
  spec, robot = _kit("g1_23", [{"name": "imu_quat", "dim": 4}, {"name": "gyro", "dim": 3}])
  plan = obs_spec.resolve(spec, robot)
  q = np.array([0.5, 0.5, 0.5, 0.5])
  x1, x2 = np.zeros(plan.kit_dim), np.zeros(plan.kit_dim)
  x1[:4], x2[:4] = q, -q
  assert not np.allclose(plan.apply_obs(x1), plan.apply_obs(x2))


# ============================================================================
# Batch, compliance.
# ============================================================================
def test_dynamic_batch_matches_row_by_row(tmp_path):
  robot = robot_config.load("g1_23")
  spec, robot = _kit("g1_23", _default_terms(robot), shuffle_joints=True, batch="batch")
  plan = obs_spec.resolve(spec, robot)
  src = _mlp_onnx(tmp_path / "t.onnx", plan.train_dim, 23, batch="batch")
  out = str(tmp_path / "k.onnx")
  assert onnx_io_adapter.adapt_file(src, plan, out) < 1e-5
  s = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
  x = np.random.default_rng(0).normal(size=(5, plan.kit_dim)).astype(np.float32)
  whole = s.run(None, {"kit_obs": x})[0]
  rows = np.vstack([s.run(None, {"kit_obs": x[i:i + 1]})[0] for i in range(5)])
  np.testing.assert_allclose(whole, rows, atol=1e-6)


def test_adapted_files_are_compliant(tmp_path):
  import onnx_compliance  # pylint: disable=g-import-not-at-top
  robot = robot_config.load("r1_26")
  spec, robot = _kit("r1_26", _default_terms(robot), shuffle_joints=True)
  _, out, _ = _adapted(tmp_path, spec, robot)
  # the fixture is written by onnx 1.2x defaults (IR 14): too new for old runtimes
  assert onnx_compliance.main(["--onnx", out, "--no_signature", "--min_ort", "1.14"]) == 1
  # --write_compat lowers IR/opset, then the copy passes (parity checked inside)
  compat = str(tmp_path / "compat.onnx")
  assert onnx_compliance.main(["--onnx", out, "--no_signature", "--min_ort", "1.14",
                               "--write_compat", compat]) == 0
  assert onnx.load(compat).ir_version <= 8
