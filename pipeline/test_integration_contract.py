"""Obs spec (PR #5) x policy contract (PR #7) x safety gate (PR #6), CPU only.

The low-pass contract is baked into the ONNX as
  out = clamp(alpha * net(obs) + (1 - alpha) * obs[last_action], lo, hi)
so the slice MUST point at the newest last-action frame. With an organizer
spec the training layout puts extra terms after last_action (rehearsal kit B:
projected_gravity, ref_joint_*), so "the last nj values" is wrong there.

  python -m pytest pipeline/test_integration_contract.py
Needs numpy, pyyaml; the ONNX tests also onnx + onnxruntime (else skipped).
"""

from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
import export_policy  # pylint: disable=g-import-not-at-top,wrong-import-position
from robots import obs_spec  # pylint: disable=g-import-not-at-top,wrong-import-position
from robots import robot_config  # pylint: disable=g-import-not-at-top,wrong-import-position

KIT_A = os.path.join(REPO, "robots/kits/rehearsal/A_g1_23_reorder_scales.yaml")
KIT_B = os.path.join(REPO, "robots/kits/rehearsal/B_g1_23_no_se_gravity_history.yaml")


def _terms(plan, nj):
  return [(n, obs_spec.term_size(n, nj), h) for n, h in plan.train_terms]


def test_slice_default_layout_is_the_tail():
  robot = robot_config.load("g1_23")
  terms = [(n, s, 0) for n, s in robot.actor_obs_layout(True)]
  dim = robot.actor_obs_dim(True)
  assert export_policy.last_action_slice(terms) == (dim - robot.nj, dim)


def test_slice_kit_b_is_not_the_tail():
  plan = obs_spec.load_plan(KIT_B, "g1_23")
  start, end = export_policy.last_action_slice(_terms(plan, 23))
  # history 4 -> newest frame = last 23 values of the 5*23 block at [251, 366)
  assert (start, end) == (343, 366)
  assert end != plan.train_dim   # extra terms come after last_action


def test_slice_needs_last_action():
  with pytest.raises(ValueError, match="no last_action"):
    export_policy.last_action_slice([("base_ang_vel", 3, 0)])


def test_contract_params_carries_slice(monkeypatch):
  monkeypatch.setenv("DR_CONTRACT", "lpf")
  c = export_policy.contract_params(23, (343, 366))
  assert c["alpha"] == 0.5 and (c["last_action_start"], c["last_action_end"]) == (343, 366)
  with pytest.raises(ValueError):
    export_policy.contract_params(23, (343, 360))


def _mlp(path, n_in, n_out):
  onnx = pytest.importorskip("onnx")
  pytest.importorskip("onnxruntime")
  from onnx import helper, numpy_helper, TensorProto  # pylint: disable=g-import-not-at-top
  rng = np.random.default_rng(0)
  w = rng.standard_normal((n_in, n_out)).astype(np.float32) * 0.1
  g = helper.make_graph(
      [helper.make_node("MatMul", ["obs", "W"], ["h"]),
       helper.make_node("Tanh", ["h"], ["actions"])], "mlp",
      [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, n_in])],
      [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, n_out])],
      [numpy_helper.from_array(w, "W")])
  onnx.save_model(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]),
                  str(path))
  return str(path), w


def _run(path, x):
  import onnxruntime as ort  # pylint: disable=g-import-not-at-top
  s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
  return s.run(None, {s.get_inputs()[0].name: x.astype(np.float32)})[0]


@pytest.mark.parametrize("kit", [KIT_A, KIT_B])
def test_baked_lpf_then_kit_adapter_is_exact(tmp_path, monkeypatch, kit):
  """export --kit_spec with DR_CONTRACT=lpf, then tools/onnx_io_adapter.py."""
  sys.path.insert(0, os.path.join(REPO, "tools"))
  import onnx_io_adapter  # pylint: disable=g-import-not-at-top
  plan = obs_spec.load_plan(kit, "g1_23")
  path, w = _mlp(tmp_path / "policy_train_layout.onnx", plan.train_dim, 23)
  monkeypatch.setenv("DR_CONTRACT", "lpf")
  la = export_policy.last_action_slice(_terms(plan, 23))
  c = export_policy.contract_params(23, la)
  export_policy.bake_contract_onnx(path, c)

  rng = np.random.default_rng(1)
  x = rng.standard_normal((1, plan.train_dim)).astype(np.float32)
  want = 0.5 * np.tanh(x @ w) + 0.5 * x[:, la[0]:la[1]]
  np.testing.assert_allclose(_run(path, x), want, atol=1e-5)

  out = str(tmp_path / "kit.onnx")
  err = onnx_io_adapter.adapt_file(path, plan, out)
  assert err < 1e-5
  xk = rng.standard_normal((1, plan.kit_dim)).astype(np.float32)
  xt = plan.apply_obs(xk.astype(np.float64)).astype(np.float32)
  want_k = plan.apply_act(0.5 * np.tanh(xt @ w) + 0.5 * xt[:, la[0]:la[1]])
  np.testing.assert_allclose(_run(out, xk), want_k, atol=1e-4)


def test_baked_lpf_closed_loop_matches_training_filter(tmp_path, monkeypatch):
  """Kit runtime feeds the kit output back as last action -> same a_f as training."""
  plan = obs_spec.load_plan(KIT_A, "g1_23")
  sys.path.insert(0, os.path.join(REPO, "tools"))
  import onnx_io_adapter  # pylint: disable=g-import-not-at-top
  path, w = _mlp(tmp_path / "p.onnx", plan.train_dim, 23)
  monkeypatch.setenv("DR_CONTRACT", "lpf")
  la = export_policy.last_action_slice(_terms(plan, 23))
  export_policy.bake_contract_onnx(path, export_policy.contract_params(23, la))
  out = str(tmp_path / "kit.onnx")
  onnx_io_adapter.adapt_file(path, plan, out)
  # kit vector positions of its "actions" term
  off = 0
  for t in plan.kit_terms:
    n = t.dim * (t.history + 1)
    if t.ours == "last_action":
      kit_la = (off, off + n)
    off += n
  rng = np.random.default_rng(2)
  a_f = np.zeros(23)          # training filter state (our convention)
  a_kit_prev = plan.apply_act(a_f[None])[0]
  for _ in range(5):
    xk = rng.standard_normal((1, plan.kit_dim))
    xk[0, kit_la[0]:kit_la[1]] = a_kit_prev
    xt = plan.apply_obs(xk)
    a_f = 0.5 * np.tanh(xt.astype(np.float32) @ w)[0] + 0.5 * a_f
    a_kit_prev = _run(out, xk)[0].astype(np.float64)
    np.testing.assert_allclose(plan.apply_act(a_f[None])[0], a_kit_prev, atol=1e-4)


def test_safety_refuses_kit_layout_file(tmp_path):
  """safety_check must not feed the profile layout to a kit-layout ONNX."""
  pytest.importorskip("mujoco")
  pytest.importorskip("onnxruntime")
  bundle = os.path.join(REPO, "runs", "mjcf", "g1_23_mjcf")
  if not os.path.exists(os.path.join(bundle, "policy.onnx")):
    pytest.skip("no sim2sim bundle")
  d = tmp_path / "export"
  d.mkdir()
  shutil.copy(os.path.join(bundle, "policy.onnx"), d / "policy.onnx")
  plan = obs_spec.load_plan(KIT_A, "g1_23")
  (d / "obs_plan.json").write_text(json.dumps({"train": plan.train_json(23)}))
  sys.path.insert(0, os.path.join(REPO, "tools"))
  import safety_check  # pylint: disable=g-import-not-at-top
  rc = safety_check.main([
      "--robot", "g1_23", "--onnx", str(d / "policy.onnx"),
      "--motion", os.path.join(bundle, "ref.npz"),
      "--train_xml", os.path.join(bundle, "g1_23_scene.xml"),
      "--scenarios", "nominal", "--quick", "--seconds", "1"])
  assert rc == 2


def test_safety_train_layout_terms_kit_b():
  pytest.importorskip("mujoco")
  sys.path.insert(0, REPO)
  from tools.safety import sim  # pylint: disable=g-import-not-at-top
  plan = obs_spec.load_plan(KIT_B, "g1_23")
  import tempfile  # pylint: disable=g-import-not-at-top
  with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
    json.dump(plan.train_json(23), f)
  terms = sim.obs_terms_from_train_spec(f.name, 23)
  os.unlink(f.name)
  assert sum(t[1] * (t[2] + 1) for t in terms) == plan.train_dim
  assert [t[0] for t in terms] == [n for n, _ in plan.train_terms]
