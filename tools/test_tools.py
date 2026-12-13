"""Tests for tools/check_interface.py and tools/validate_onnx.py.

  .venv-tools/bin/python -m pytest tools/ -v
check_interface needs pyyaml; validate_onnx tests need onnx + onnxruntime
(skipped otherwise).
"""

import copy
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..")
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
import check_interface  # pylint: disable=g-import-not-at-top,wrong-import-position
import validate_onnx  # pylint: disable=g-import-not-at-top,wrong-import-position
from robots import robot_config  # pylint: disable=g-import-not-at-top,wrong-import-position

EXAMPLE = os.path.join(REPO, "robots", "starter_kit_example_g1_29.yaml")
TEMPLATE = os.path.join(REPO, "robots", "starter_kit_template.yaml")


@pytest.fixture(name="kit")
def fixture_kit():
  return robot_config._read_structured(EXAMPLE)  # pylint: disable=protected-access


@pytest.fixture(name="g1")
def fixture_g1():
  return robot_config.load("g1_29")


def _msgs(rep):
  return " | ".join(i["msg"] for i in rep.mismatches)


# --- check_interface ---------------------------------------------------------


def test_example_kit_matches(g1, kit):
  rep = check_interface.check(g1, kit)
  assert rep.mismatches == [], _msgs(rep)


def test_cli_exit_codes(tmp_path, kit):
  assert check_interface.main([f"--spec={EXAMPLE}"]) == 0
  assert check_interface.main([f"--spec={TEMPLATE}"]) == 0  # nothing given
  kit["action"]["dim"] = 23
  p = tmp_path / "k.json"
  p.write_text(json.dumps(kit))
  out = tmp_path / "r.json"
  assert check_interface.main([f"--spec={p}", f"--json={out}"]) == 1
  assert json.loads(out.read_text())["mismatches"] >= 1
  assert check_interface.main(["--spec=/nonexistent.yaml"]) == 2


def test_23dof_kit_is_reported(g1, kit):
  drop = {"waist_roll_joint", "waist_pitch_joint", "left_wrist_pitch_joint",
          "left_wrist_yaw_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"}
  kit = copy.deepcopy(kit)
  keep = [i for i, n in enumerate(kit["joint_order"]) if n not in drop]
  kit["joint_order"] = [kit["joint_order"][i] for i in keep]
  kit["default_joint_pos"] = [kit["default_joint_pos"][i] for i in keep]
  kit["num_joints"] = 23
  kit["action"]["dim"] = 23
  kit["observations"] = [{"name": "base_ang_vel", "dim": 3},
                         {"name": "projected_gravity", "dim": 3},
                         {"name": "joint_pos", "dim": 23}]
  kit["onnx"]["inputs"][0]["shape"] = [1, 29]
  kit["onnx"]["outputs"][0]["shape"] = [1, 23]
  m = _msgs(check_interface.check(g1, kit))
  assert "joint count: ours 29, kit 23" in m
  assert "our joints not in kit" in m and "waist_roll_joint" in m
  assert "action dim: ours 29, kit 23" in m
  assert "projected_gravity" in m                    # feature we do not have
  assert "our term 'joint_vel' is not in the kit" in m
  assert "joint_pos'->joint_pos_rel: ours 29, kit 23" in m
  assert "outputs shape" in m


def test_reordered_joints(g1, kit):
  kit = copy.deepcopy(kit)
  kit["joint_order"][0], kit["joint_order"][1] = kit["joint_order"][1], kit["joint_order"][0]
  kit.pop("default_joint_pos")
  rep = check_interface.check(g1, kit)
  # A pure joint reorder compiles in robots/obs_spec.py -> the adapter handles
  # it: reported as ADAPTER, not as a MISMATCH to fix by hand.
  assert any(i["status"] == "ADAPTER" and "different order" in i["msg"] for i in rep.items)
  assert "different order" not in _msgs(rep)


def test_rounded_gains_are_not_mismatches(g1, kit):
  kit = copy.deepcopy(kit)
  kit["kp"] = [round(v, 1) for v in g1.kp]          # kits publish rounded gains
  kit["kd"] = [round(v, 2) for v in g1.kd]
  assert "kp differs" not in _msgs(check_interface.check(g1, kit))
  kit["kp"] = [v * 1.1 for v in g1.kp]               # 10 % off is still reported
  assert "kp differs" in _msgs(check_interface.check(g1, kit))


def test_obs_width_hint_points_to_no_se(g1, kit):
  kit = copy.deepcopy(kit)
  kit.pop("observations")
  kit["obs_dim"] = 154
  kit["onnx"]["inputs"][0]["shape"] = [1, 154]
  m = _msgs(check_interface.check(g1, kit))
  assert "MATCHES - use that flag" in m
  assert check_interface.check(g1, kit, has_state_estimation=False).mismatches == []


def test_wrong_onnx_name_and_rate(g1, kit):
  kit = copy.deepcopy(kit)
  kit["onnx"]["inputs"][0]["name"] = "observation"
  kit["onnx"]["inputs"][0]["shape"] = ["batch", 160]   # dynamic batch is fine
  kit["control_hz"] = 100
  m = _msgs(check_interface.check(g1, kit))
  assert "inputs name: ours obs, kit observation" in m
  assert "control rate" in m
  assert "inputs shape" not in m


# --- validate_onnx -----------------------------------------------------------


def _mlp_onnx(path, n_in, n_out, external=False, in_name="obs", out_name="actions",
              batch=1):
  onnx = pytest.importorskip("onnx")
  pytest.importorskip("onnxruntime")
  from onnx import helper, numpy_helper, TensorProto  # pylint: disable=g-import-not-at-top
  rng = np.random.default_rng(0)
  w = numpy_helper.from_array(rng.standard_normal((n_in, n_out)).astype(np.float32) * 0.1, "W")
  b = numpy_helper.from_array(np.zeros(n_out, np.float32), "B")
  g = helper.make_graph(
      [helper.make_node("MatMul", [in_name, "W"], ["h"]),
       helper.make_node("Add", ["h", "B"], ["z"]),
       helper.make_node("Tanh", ["z"], [out_name])],
      "mlp",
      [helper.make_tensor_value_info(in_name, TensorProto.FLOAT, [batch, n_in])],
      [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [batch, n_out])],
      [w, b])
  m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
  onnx.save_model(m, str(path), save_as_external_data=external,
                  all_tensors_to_one_file=True, location=os.path.basename(str(path)) + ".data",
                  size_threshold=0)
  return str(path)


def _statuses(res, check_prefix):
  return [r["status"] for r in res.rows if r["check"].startswith(check_prefix)]


def test_good_model_passes(tmp_path):
  p = _mlp_onnx(tmp_path / "p.onnx", 160, 29)
  spec = validate_onnx.spec_from_args(None, "g1_29", False)
  res, metrics = validate_onnx.validate(p, spec, n_latency=100)
  assert not res.failed, res.rows
  assert metrics["lat_ms_p99"] < 20.0 and metrics["external_tensors"] == 0


def test_external_data_fails_and_is_fixable(tmp_path):
  p = _mlp_onnx(tmp_path / "p.onnx", 160, 29, external=True)
  assert os.path.exists(p + ".data")
  spec = validate_onnx.spec_from_args(None, "g1_29", False)
  res, _ = validate_onnx.validate(p, spec, n_latency=50)
  assert "FAIL" in _statuses(res, "single self-contained")
  out = str(tmp_path / "single.onnx")
  assert validate_onnx.main([f"--onnx={p}", f"--write_single_file={out}", "--n=50"]) == 0


def test_shape_name_mismatch_fails(tmp_path):
  p = _mlp_onnx(tmp_path / "p.onnx", 160, 29, in_name="observation")
  spec = validate_onnx.spec_from_args(None, "g1_29", True)  # no_se -> 154
  res, _ = validate_onnx.validate(p, spec, n_latency=50)
  assert "FAIL" in _statuses(res, "inputs name")
  assert "FAIL" in _statuses(res, "inputs 'observation' shape")


def test_spec_from_kit_and_latency_budget(tmp_path):
  p = _mlp_onnx(tmp_path / "p.onnx", 160, 29)
  spec = validate_onnx.spec_from_args(EXAMPLE, None, False)
  assert spec["budget_ms"] == 20 and spec["inputs"][0]["shape"] == [1, 160]
  spec["budget_ms"] = 1e-9  # impossible budget -> latency check must fail
  res, _ = validate_onnx.validate(p, spec, n_latency=20)
  assert _statuses(res, "CPU latency") == ["FAIL"]


def test_dynamic_batch_model(tmp_path):
  p = _mlp_onnx(tmp_path / "p.onnx", 160, 29, batch="N")
  spec = validate_onnx.spec_from_args(None, "g1_29", False)
  res, _ = validate_onnx.validate(p, spec, n_latency=20)
  assert not res.failed, res.rows


def test_template_kit_is_rejected_until_filled():
  with pytest.raises(ValueError, match="not filled"):
    validate_onnx.spec_from_args(TEMPLATE, None, False)
