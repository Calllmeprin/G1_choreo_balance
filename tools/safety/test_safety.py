"""Tests for the safety gate (tools/safety + tools/safety_check.py).

  .venv-tools/bin/python -m pytest tools/safety -v

Unit tests (config, checks on synthetic logs) need only numpy + pyyaml.
Integration tests need mujoco + onnxruntime + onnx and a sim2sim bundle
(g1_23_mjcf/ from tools/sim2sim, with g1_23_scene.xml, policy.onnx, ref.npz);
set SAFETY_TEST_BUNDLE to its folder (default runs/mjcf/g1_23_mjcf), else skipped.
They also prove the gate catches bad policies: zero actions (falls), NaN
output, and the real policy with its actions x3 (jerky).
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from tools.safety import checks  # pylint: disable=wrong-import-position
from tools.safety import config  # pylint: disable=wrong-import-position

import yaml  # pylint: disable=wrong-import-position,g-bad-import-order

PROFILE = os.path.join(REPO, "robots", "profiles", "g1_23.yaml")
BUNDLE = os.environ.get("SAFETY_TEST_BUNDLE",
                        os.path.join(REPO, "runs", "mjcf", "g1_23_mjcf"))


# ============================================================================
# Config.
# ============================================================================
def test_default_config_loads_and_set_overrides():
  cfg = config.load_config(sets=["thresholds.joint_vel_max_rad_s=12",
                                 "scenarios.push_2x.required=true",
                                 "scenarios.combined=null"])
  assert cfg["thresholds"]["joint_vel_max_rad_s"] == 12
  assert cfg["scenarios"]["push_2x"]["required"] is True
  assert "combined" not in cfg["scenarios"]
  assert "nominal" in cfg["scenarios"]


def test_scenario_threshold_override():
  cfg = config.load_config()
  thr = config.scenario_thresholds(cfg, cfg["scenarios"]["clip_targets"])
  assert thr["target_beyond_limit_frac_max"] is None
  assert thr["joint_vel_max_rad_s"] == cfg["thresholds"]["joint_vel_max_rad_s"]


# ============================================================================
# Checks on synthetic logs (no simulator).
# ============================================================================
def _prof():
  with open(PROFILE, encoding="utf-8") as f:
    return yaml.safe_load(f)


def _log(prof, n=200, fell=False, action=None, q=None, tau=None, qd=None):
  from tools.safety.sim import RolloutLog  # pylint: disable=g-import-not-at-top
  nj = len(prof["joints"])
  default = np.array(prof["default_pose"]["joint_pos"])
  l = RolloutLog("t", 0, 0.02, 0.005, n)
  l.steps_done, l.fell = n, fell
  l.fall_reason = "test" if fell else ""
  l.q = q if q is not None else np.tile(default, (4 * n, 1))
  l.qd = qd if qd is not None else np.zeros((4 * n, nj))
  l.tau = tau if tau is not None else np.zeros((4 * n, nj))
  l.self_contacts = np.zeros(4 * n)
  l.nonfoot_ground = np.zeros(4 * n)
  l.action = action if action is not None else np.zeros((n, nj))
  l.target = np.tile(default, (n, 1))
  l.tilt_deg = np.full(n, 5.0)
  l.base_z = np.full(n, 0.75)
  l.torso_err = np.full(n, 0.03)
  return l


def _status(results, name):
  return next(r for r in results if r.name == name).status


def test_clean_log_passes_everything():
  prof, cfg = _prof(), config.load_config()
  res = checks.run_checks([_log(prof)], cfg["thresholds"], prof, {}, True)
  assert not [r for r in res if r.status == "FAIL"], res


def test_each_check_catches_its_problem():
  prof, cfg = _prof(), config.load_config()
  thr, nj = cfg["thresholds"], len(prof["joints"])
  # survival
  assert _status(checks.run_checks([_log(prof, fell=True)], thr, prof, {}, True),
                 "survival_rate") == "FAIL"
  # joint pushed 0.1 rad past the hard stop
  q = np.tile(np.array(prof["default_pose"]["joint_pos"]), (800, 1))
  q[100, 3] = prof["limits"][3][1] + 0.1
  assert _status(checks.run_checks([_log(prof, q=q)], thr, prof, {}, True),
                 "joint_limit_margin_min") == "FAIL"
  # torque saturated half the time
  tau = np.zeros((800, nj))
  tau[::2, 0] = 200.0
  assert _status(checks.run_checks([_log(prof, tau=tau)], thr, prof, {}, True),
                 "torque_sat_frac") == "FAIL"
  # joint speed
  qd = np.zeros((800, nj))
  qd[10, 5] = 99.0
  assert _status(checks.run_checks([_log(prof, qd=qd)], thr, prof, {}, True),
                 "joint_vel_max") == "FAIL"
  # bang-bang actions
  a = np.zeros((200, nj))
  a[::2] = 5.0
  res = checks.run_checks([_log(prof, action=a)], thr, prof, {}, True)
  assert _status(res, "action_rate_max") == "FAIL"
  assert _status(res, "action_jerk_max") == "FAIL"


def test_optional_scenario_turns_fail_into_warn():
  prof, cfg = _prof(), config.load_config()
  res = checks.run_checks([_log(prof, fell=True)], cfg["thresholds"], prof, {}, False)
  assert _status(res, "survival_rate") == "WARN"


def test_null_threshold_is_info():
  prof, cfg = _prof(), config.load_config()
  thr = dict(cfg["thresholds"], joint_vel_max_rad_s=None)
  qd = np.full((800, len(prof["joints"])), 99.0)
  assert _status(checks.run_checks([_log(prof, qd=qd)], thr, prof, {}, True),
                 "joint_vel_max") == "INFO"


def test_plugin_check_registers():
  @checks.check("unit_test_plugin")
  def _plugin(logs, thr, prof, scenario=None):  # pylint: disable=unused-argument
    return [checks.Result.gate("plugin_metric", 2.0, 1.0, "<=")]
  try:
    prof, cfg = _prof(), config.load_config()
    res = checks.run_checks([_log(prof)], cfg["thresholds"], prof, {}, True)
    assert _status(res, "plugin_metric") == "FAIL"
  finally:
    checks.CHECKS.pop("unit_test_plugin")


# ============================================================================
# Integration: real MuJoCo rollouts on the sim2sim bundle.
# ============================================================================
def _need_bundle():
  for mod in ("mujoco", "onnxruntime", "onnx"):
    pytest.importorskip(mod)
  for f in ("g1_23_scene.xml", "policy.onnx", "ref.npz"):
    if not os.path.exists(os.path.join(BUNDLE, f)):
      pytest.skip(f"no sim2sim bundle at {BUNDLE}")


def _wrap_policy(src, dst, mode):
  """Writes a bad variant of policy.onnx: zeros, NaN, or actions x3."""
  import onnx  # pylint: disable=g-import-not-at-top
  from onnx import helper, TensorProto  # pylint: disable=g-import-not-at-top
  m = onnx.load(src)
  out = m.graph.output[0].name
  for node in m.graph.node:
    node.output[:] = [o + "_orig" if o == out else o for o in node.output]
  k = {"zero": 0.0, "nan": float("nan"), "x3": 3.0}[mode]
  m.graph.initializer.append(helper.make_tensor("k_bad", TensorProto.FLOAT, [], [k]))
  op = "Add" if mode == "nan" else "Mul"
  m.graph.node.append(helper.make_node(op, [out + "_orig", "k_bad"], [out]))
  onnx.save(m, dst)


def _run(onnx_path, scenarios, extra=()):
  sys.path.insert(0, os.path.join(REPO, "tools"))
  import safety_check  # pylint: disable=g-import-not-at-top
  return safety_check.main([
      "--robot", "g1_23", "--onnx", onnx_path,
      "--motion", os.path.join(BUNDLE, "ref.npz"),
      "--train_xml", os.path.join(BUNDLE, "g1_23_scene.xml"),
      "--scenarios", scenarios, "--quick", "--seconds", "8", *extra])


def test_good_policy_passes_nominal():
  _need_bundle()
  assert _run(os.path.join(BUNDLE, "policy.onnx"), "nominal,gains_low,latency_1") == 0


@pytest.mark.parametrize("mode", ["zero", "nan", "x3"])
def test_bad_policies_fail(tmp_path, mode):
  _need_bundle()
  bad = str(tmp_path / f"policy_{mode}.onnx")
  _wrap_policy(os.path.join(BUNDLE, "policy.onnx"), bad, mode)
  assert _run(bad, "nominal") == 1
