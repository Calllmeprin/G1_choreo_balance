"""Regression tests for the 11 Dec second review (silent-wrong failures), CPU.

  python -m pytest pipeline/test_review_1211.py
Needs numpy, pyyaml, scipy; the ONNX tests also onnx + onnxruntime (else skipped).
"""

from __future__ import annotations

import copy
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
KIT_C = os.path.join(REPO, "robots/kits/rehearsal/C_r1_frame_major_quat_abs.yaml")


# --- 1) per-element clip bounds follow the kit's joint / quat order ----------
def _kit(path):
  return copy.deepcopy(robot_config._read_structured(path))  # pylint: disable=protected-access


def test_clip_per_joint_is_permuted_to_our_order():
  spec = _kit(KIT_A)
  robot = robot_config.load("g1_23")
  order = spec["joint_order"]
  for o in spec["observations"]:
    if o["name"] == "joint_vel":
      # kit joint j (kit order) clipped to +-(j+1) in KIT units (scale 0.05)
      o["clip"] = [[-(j + 1) for j in range(23)], [j + 1 for j in range(23)]]
  plan = obs_spec.resolve(spec, robot)
  lo, hi = map(np.asarray, plan.train_clip["joint_vel"])
  want = np.array([order.index(n) + 1 for n in robot.joint_names]) / 0.05
  np.testing.assert_allclose(hi, want)
  np.testing.assert_allclose(lo, -want)
  # and the note that export-only reuses an UNclipped checkpoint
  assert any("trained WITHOUT that clip" in n for n in plan.notes)


def test_clip_open_side_and_quat_order():
  spec = _kit(KIT_C)
  robot = robot_config.load("r1")
  for o in spec["observations"]:
    if o["name"] == "imu_quat":                     # kit order x, y, z, w
      o["clip"] = [None, [0.1, 0.2, 0.3, 0.9]]
  plan = obs_spec.resolve(spec, robot)
  lo, hi = map(np.asarray, plan.train_clip["base_quat"])
  np.testing.assert_allclose(hi, [0.9, 0.1, 0.2, 0.3])  # ours w, x, y, z
  assert np.all(lo <= -1e29)


def test_clip_needs_two_sides():
  spec = _kit(KIT_A)
  spec["observations"][0]["clip"] = [1.0]
  with pytest.raises(obs_spec.SpecError, match="clip"):
    obs_spec.resolve(spec, robot_config.load("g1_23"))


# --- 2) export adopts the run's policy contract (dr.json) --------------------
def _run_dir(tmp_path, components, alpha=0.5):
  run = tmp_path / "run"
  (run / "train" / "sub").mkdir(parents=True)
  d = {"label": "x", "components": components}
  if "lpf" in components:
    d["lpf_alpha"] = alpha
  (run / "dr.json").write_text(json.dumps(d))
  ck = run / "train" / "sub" / "model_10.pt"
  ck.write_text("")
  return str(ck)


def test_contract_from_dr_json_when_env_unset(tmp_path, monkeypatch):
  monkeypatch.delenv("DR_CONTRACT", raising=False)
  ck = _run_dir(tmp_path, ["delay", "smooth", "lpf", "cliptargets"])
  spec, src = export_policy.resolve_contract(ck)
  assert spec == "lpf,cliptargets" and src.endswith("dr.json")


def test_contract_env_clash_is_an_error(tmp_path, monkeypatch):
  ck = _run_dir(tmp_path, ["lpf"])
  monkeypatch.setenv("DR_CONTRACT", "")
  with pytest.raises(ValueError, match="trained with lpf"):
    export_policy.resolve_contract(ck)
  monkeypatch.setenv("DR_CONTRACT", "lpf")
  assert export_policy.resolve_contract(ck)[0] == "lpf"
  # explicit override wins (with a warning)
  assert export_policy.resolve_contract(ck, "none")[0] == ""


def test_contract_alpha_change_is_an_error(tmp_path, monkeypatch):
  monkeypatch.delenv("DR_CONTRACT", raising=False)
  ck = _run_dir(tmp_path, ["lpf"], alpha=0.3)
  with pytest.raises(ValueError, match="lpf_alpha"):
    export_policy.resolve_contract(ck)


def test_contract_without_dr_json_is_none(tmp_path, monkeypatch):
  monkeypatch.delenv("DR_CONTRACT", raising=False)
  ck = tmp_path / "model_1.pt"
  ck.write_text("")
  assert export_policy.resolve_contract(str(ck))[0] == ""


# --- 3) kit-layout files are marked and refused by our-layout tools ----------
def _mlp(path, n_in, n_out):
  onnx = pytest.importorskip("onnx")
  pytest.importorskip("onnxruntime")
  from onnx import helper, numpy_helper, TensorProto  # pylint: disable=g-import-not-at-top
  w = np.random.default_rng(0).standard_normal((n_in, n_out)).astype(np.float32) * 0.1
  g = helper.make_graph(
      [helper.make_node("MatMul", ["obs", "W"], ["actions"])], "mlp",
      [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, n_in])],
      [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, n_out])],
      [numpy_helper.from_array(w, "W")])
  onnx.save_model(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]),
                  str(path))
  return str(path)


def test_adapter_marks_kit_layout_and_safety_refuses_copies(tmp_path):
  pytest.importorskip("mujoco")
  import onnxruntime as ort  # pylint: disable=g-import-not-at-top
  sys.path.insert(0, os.path.join(REPO, "tools"))
  import onnx_io_adapter  # pylint: disable=g-import-not-at-top
  import safety_check  # pylint: disable=g-import-not-at-top
  plan = obs_spec.load_plan(KIT_A, "g1_23")
  src = _mlp(tmp_path / "train.onnx", plan.train_dim, 23)
  out = tmp_path / "kit.onnx"
  assert onnx_io_adapter.adapt_file(src, plan, str(out)) < 1e-5
  # copied away from obs_plan.json (export-only CLI path, deliver/ folder)
  deliver = tmp_path / "deliver"
  deliver.mkdir()
  shutil.copy(out, deliver / "policy.onnx")
  s = ort.InferenceSession(str(deliver / "policy.onnx"), providers=["CPUExecutionProvider"])
  assert s.get_modelmeta().custom_metadata_map["bearhuss.obs_layout"] == "kit"
  assert "KIT-layout" in safety_check.refuse_reason(str(deliver / "policy.onnx"), s)
  s2 = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
  assert safety_check.refuse_reason(src, s2) is None


def test_safety_refuses_failed_export_folder(tmp_path):
  pytest.importorskip("mujoco")
  import onnxruntime as ort  # pylint: disable=g-import-not-at-top
  sys.path.insert(0, os.path.join(REPO, "tools"))
  import safety_check  # pylint: disable=g-import-not-at-top
  src = _mlp(tmp_path / "policy.onnx", 130, 23)
  (tmp_path / "EXPORT_FAILED.txt").write_text("exit 4")
  s = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
  assert "EXPORT_FAILED" in safety_check.refuse_reason(src, s)


# --- 4) routine fps must be what new_clip.sh assumes --------------------------
def test_chain_clips_rejects_non_30_fps(tmp_path):
  pytest.importorskip("scipy")
  sys.path.insert(0, os.path.join(REPO, "tools", "routine"))
  import chain_clips  # pylint: disable=g-import-not-at-top
  cfg = robot_config.load("g1_29")
  m = np.tile(chain_clips.stance_frame(cfg, np.zeros(2), 0.0), (40, 1))
  np.savetxt(tmp_path / "a.csv", m, delimiter=",")
  ok, side = chain_clips.build({"clips": [{"csv": "a.csv"}]}, str(tmp_path))
  assert side["fps"] == 30 and ok.shape[1] == 36
  with pytest.raises(ValueError, match="fps 50"):
    chain_clips.build({"fps": 50, "clips": [{"csv": "a.csv"}]}, str(tmp_path))
