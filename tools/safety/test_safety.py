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


# ============================================================================
# Stage show, sampled perturbations, drift, sensitivity, motion check.
# ============================================================================
def test_resolve_scenario_draws_ranges_per_seed():
  from tools.safety import sim  # pylint: disable=g-import-not-at-top
  sc = {"friction_scale": [0.5, 1.0], "kp_scale": [0.9, 1.1], "mass_scale": 1.1,
        "latency_steps_episode": [0.0, 1.0]}
  a, pa = sim.resolve_scenario(sc, 0, 23, 4)
  b, pb = sim.resolve_scenario(sc, 1, 23, 4)
  a2, _ = sim.resolve_scenario(sc, 0, 23, 4)
  assert 0.5 <= a["friction_scale"] <= 1.0 and a["mass_scale"] == 1.1
  assert a["kp_scale"].shape == (23,) and a["friction_scale"] != b["friction_scale"]
  assert a["friction_scale"] == a2["friction_scale"]          # deterministic
  assert a["latency_steps"][0] == a["latency_steps"][1]       # fixed per seed
  assert a["latency_steps"][0] * 4 == round(a["latency_steps"][0] * 4)
  assert set(pa) == {"friction_scale", "kp_scale_mean", "latency_steps"}
  assert "mass_scale" not in pb


def test_drift_check_and_sensitivity_table():
  from tools.safety import sensitivity  # pylint: disable=g-import-not-at-top
  prof, cfg = _prof(), config.load_config()
  l = _log(prof)
  l.xy_err, l.travel = np.linspace(0, 0.8, 200), np.linspace(0, 1.5, 200)
  thr = dict(cfg["thresholds"], drift_xy_max_m=0.5, stage_radius_m=None)
  res = checks.run_checks([l], thr, prof, {}, True)
  assert _status(res, "drift_xy_max") == "FAIL"
  assert _status(res, "travel_max") == "INFO"
  # falls only at low friction -> the low bucket holds all falls
  logs = []
  for i, f in enumerate(np.linspace(0.5, 1.25, 30)):
    g = _log(prof, n=10, fell=f < 0.7)
    g.params = {"friction_scale": f, "kp_scale_mean": 1.0 + 0.01 * (i % 3)}
    logs.append(g)
  rows = sensitivity.table(logs)
  fr = [r for r in rows if r["param"] == "friction_scale"]
  assert fr[0]["falls"] == sum(r["falls"] for r in fr) > 0
  sp = sensitivity.spread(rows)
  assert sp["friction_scale"] > sp.get("kp_scale_mean", 0.0)


def test_staged_motion_starts_and_ends_standing():
  _need_bundle()
  from tools.safety import sim, stage  # pylint: disable=g-import-not-at-top
  prof = _prof()
  mo = sim.load_motion(os.path.join(BUNDLE, "ref.npz"), len(prof["joints"]))
  st = stage.staged_motion(mo, os.path.join(BUNDLE, "g1_23_scene.xml"), prof,
                           {"hold_in_s": 1.0, "ramp_in_s": 2.0, "ramp_out_s": 2.0,
                            "hold_s": 5.0}, seconds=4.0)
  default = np.array(prof["default_pose"]["joint_pos"])
  dt = prof["control_dt_s"]
  assert np.allclose(st["joint_pos"][0], default)
  assert np.allclose(st["joint_pos"][-1], default)
  n_clip = int(4.0 / dt) + 1
  assert len(st["joint_pos"]) == n_clip + int(round(10.0 / dt)) - 1
  assert stage.phase_at(st, 0) == "hold_in" and stage.phase_at(st, 10 ** 6) == "hold"
  # no teleport between frames anywhere (bodies move < 10 cm per 20 ms)
  step = np.linalg.norm(np.diff(st["body_pos_w"], axis=0), axis=-1).max()
  assert step < 0.1
  for k in ("body_pos_w", "body_quat_w", "joint_vel"):
    assert st[k].shape[0] == st["joint_pos"].shape[0]


def test_stage_and_sampled_scenarios_run():
  _need_bundle()
  assert _run(os.path.join(BUNDLE, "policy.onnx"), "stage_nominal,stage_dr") == 0


def test_check_motion_runs_on_reference():
  _need_bundle()
  from tools.safety import check_motion  # pylint: disable=g-import-not-at-top
  r = check_motion.check_motion(os.path.join(BUNDLE, "g1_23_scene.xml"), _prof(),
                                dict(np.load(os.path.join(BUNDLE, "ref.npz"))))
  assert r["frames"] > 0 and 0.0 <= r["collision_frac"] <= 1.0


def test_stage_cli_writes_training_clip(tmp_path):
  _need_bundle()
  from tools.safety import stage  # pylint: disable=g-import-not-at-top
  out = str(tmp_path / "staged.npz")
  assert stage.main(["--robot", "g1_23", "--train_xml",
                     os.path.join(BUNDLE, "g1_23_scene.xml"), "--motion",
                     os.path.join(BUNDLE, "ref.npz"), "--out", out,
                     "--seconds", "2"]) == 0
  src, st = np.load(os.path.join(BUNDLE, "ref.npz")), np.load(out)
  for k in src.files:
    assert k in st.files
    if k != "fps":
      assert st[k].shape[1:] == src[k].shape[1:], k
  assert np.isfinite(st["body_ang_vel_w"]).all()


def test_official_r1_gets_head_joints():
  """Unitree's R1 file welds the head; r1_26 needs it back (UNITREE_MUJOCO=dir)."""
  root = os.environ.get("UNITREE_MUJOCO")
  r1_26 = os.environ.get("SAFETY_TEST_R1_26_XML")
  if not root or not r1_26:
    pytest.skip("set UNITREE_MUJOCO and SAFETY_TEST_R1_26_XML")
  import mujoco  # pylint: disable=g-import-not-at-top
  from tools.safety import sim  # pylint: disable=g-import-not-at-top
  with open(os.path.join(REPO, "robots", "profiles", "r1_26.yaml"), encoding="utf-8") as f:
    prof = yaml.safe_load(f)
  spec = mujoco.MjSpec.from_file(os.path.join(root, "unitree_robots", "r1", "scene.xml"))
  before = spec.compile().body_mass.sum()
  added = sim._add_missing_joints(spec, mujoco.MjModel.from_xml_path(r1_26), prof["joints"],
                                  dict(zip(prof["joints"], prof["effort_limit_Nm"])))
  m = spec.compile()
  assert added == ["head_pitch_joint", "head_yaw_joint"]
  assert abs(m.body_mass.sum() - before) < 1e-6
  for j in added:
    m.joint(j)


# 11 Dec: Prince's threshold profile, estimator errors, control timing.
# ============================================================================
def test_prince_profile_push_sweep():
  cfg = config.load_config(profile="prince", push_scales=[0, 1, 2], episodes=7)
  sc = cfg["scenarios"]
  assert list(sc) == ["push_0x", "push_1x", "push_2x"]
  assert all(s["seeds"] == 7 for s in sc.values())
  # his levels: no push = limit overshoot 0.01 FAIL; <=1x = WARNs; >1x survival only
  assert config.scenario_thresholds(cfg, sc["push_0x"])["joint_limit_margin_min_rad"] == -0.01
  assert "joint_limit_margin_min" not in sc["push_0x"]["warn_only"]
  assert "joint_limit_margin_min" in sc["push_1x"]["warn_only"]
  assert sc["push_2x"]["min_survival"] == 0.9
  assert config.scenario_thresholds(cfg, sc["push_2x"])["torque_sat_frac_max"] is None
  assert cfg["thresholds"]["action_rate_max_rad"] == 0.5
  assert cfg["thresholds"]["joint_vel_max_rad_s"] == 20.0
  # the ness profile is untouched by the prince file
  assert config.load_config()["thresholds"]["action_rate_max_rad"] == 1.2


def test_warn_only_and_startup_jump():
  prof = _prof()
  cfg = config.load_config(profile="prince", push_scales=[1])
  sc = cfg["scenarios"]["push_1x"]
  thr = config.scenario_thresholds(cfg, sc)
  nj = len(prof["joints"])
  l = _log(prof)
  l.q0 = np.array(prof["default_pose"]["joint_pos"], float)
  a = np.zeros((200, nj))
  a[0, 2] = 0.9 / prof["action_scale"][2]     # first target 0.9 rad off the start pose
  l.action = a
  res = checks.run_checks([l], thr, prof, sc, True)
  assert _status(res, "startup_jump_max") == "WARN"          # WARN level, not FAIL
  assert next(r for r in res if r.name == "startup_jump_max").value == pytest.approx(0.9)
  # same jump with the warn level removed -> FAIL
  res = checks.run_checks([l], thr, prof, sc, True, warn_only=[])
  assert _status(res, "startup_jump_max") == "FAIL"


def test_verdict_detail_pass_with_warnings():
  from tools.safety import report  # pylint: disable=g-import-not-at-top
  w = checks.Result("x", "WARN", 1.0, 0.5, "<=")
  p = checks.Result("y", "PASS", 0.0, 0.5, "<=")
  rows = [{"name": "s", "required": True, "results": [w, p]}]
  assert report.verdict(rows, []) == "PASS"
  assert report.verdict_detail(rows, [], "PASS") == "PASS with warnings"
  assert report.verdict_detail([{"name": "s", "required": True, "results": [p]}],
                               [], "PASS") == "PASS"


def test_control_schedule():
  pytest.importorskip("mujoco")
  from tools.safety import sim  # pylint: disable=g-import-not-at-top
  # default: exactly every 4 physics steps (unchanged behaviour)
  ticks, drop, total = sim.control_schedule({}, 0, 2.0, 0.005, 0.02)
  assert total == 400 and np.array_equal(ticks, np.arange(100) * 4) and not drop.any()
  # 60 Hz on 1 ms physics: 120 ticks, ~16.7 ms apart
  ticks, _, total = sim.control_schedule({"control_hz": 60}, 0, 2.0, 0.001, 0.02)
  assert len(ticks) == 120 and total == 2000
  assert set(np.diff(ticks)) <= {16, 17}
  # jitter: strictly increasing, within +-3 ms of nominal
  ticks, _, _ = sim.control_schedule({"ctrl_jitter_ms": 3}, 1, 2.0, 0.001, 0.02)
  assert (np.diff(ticks) > 0).all()
  assert np.abs(ticks - np.arange(100) * 20).max() <= 3
  # drops: about the asked fraction, never the first tick
  _, drop, _ = sim.control_schedule({"ctrl_drop_prob": 0.3}, 2, 20.0, 0.005, 0.02)
  assert not drop[0] and 0.2 < drop.mean() < 0.4


def test_estimator_error_model():
  pytest.importorskip("mujoco")
  from tools.safety import sim  # pylint: disable=g-import-not-at-top
  v = np.array([1.0, 2.0, 3.0])
  # nothing configured -> identity
  assert np.array_equal(sim._EstimatorError({}, 0, 0.02)("base_lin_vel", v), v)  # pylint: disable=protected-access
  # constant bias of the given size, same every step
  e = sim._EstimatorError({"obs_bias": {"base_lin_vel": 0.2}}, 0, 0.02)  # pylint: disable=protected-access
  b1, b2 = e("base_lin_vel", v) - v, e("base_lin_vel", v) - v
  assert np.allclose(np.abs(b1), 0.2) and np.array_equal(b1, b2)
  # other terms untouched
  assert np.array_equal(e("base_ang_vel", v), v)
  # scale + delay: value from 2 calls ago, times 0.5
  e = sim._EstimatorError({"obs_scale_err": {"base_lin_vel": 0.5},  # pylint: disable=protected-access
                           "obs_delay_steps": {"base_lin_vel": 2}}, 0, 0.02)
  outs = [e("base_lin_vel", np.full(3, float(i))) for i in range(5)]
  assert np.allclose(outs[4], 0.5 * 2.0) and np.allclose(outs[0], 0.0)
  # drift grows like sqrt(t): std after 2500 steps of 0.02 s (50 s) ~ 0.1*sqrt(50)
  e = sim._EstimatorError({"obs_drift": {"base_lin_vel": 0.1}}, 3, 0.02)  # pylint: disable=protected-access
  for _ in range(2500):
    d = e("base_lin_vel", np.zeros(3))
  assert 0.05 < np.abs(d).max() < 3.0


def test_extra_scenario_files_load():
  for f in ("extra_estimator.yaml", "extra_timing.yaml"):
    cfg = config.load_config([os.path.join(HERE, f)])
    extra = yaml.safe_load(open(os.path.join(HERE, f), encoding="utf-8"))["scenarios"]
    assert set(extra) <= set(cfg["scenarios"])
    assert all(not cfg["scenarios"][k]["required"] for k in extra)


def test_both_profiles_and_prince_flags(tmp_path):
  _need_bundle()
  rc = _run(os.path.join(BUNDLE, "policy.onnx"), "nominal,push_0x",
            ["--threshold_profile", "both", "--push_scales", "0", "--episodes", "1",
             "--out_dir", str(tmp_path)])
  assert rc in (0, 1)
  for f in ("report.md", "report_prince.md", "summary.json", "episodes.csv"):
    assert (tmp_path / f).exists(), f
  import json  # pylint: disable=g-import-not-at-top
  s = json.load(open(tmp_path / "summary.json", encoding="utf-8"))
  assert set(s["profiles"]) == {"ness", "prince"}


def test_timing_and_estimator_scenarios_run():
  _need_bundle()
  assert _run(os.path.join(BUNDLE, "policy.onnx"),
              "rate_40hz,drop_5pct,se_linvel_bias_0p1",
              ["--config", os.path.join(HERE, "extra_timing.yaml"),
               "--config", os.path.join(HERE, "extra_estimator.yaml")]) == 0


def test_prince_drift_above_1x_only_warns():
  sc = config.load_config(profile="prince", push_scales=[0, 1, 2])["scenarios"]
  assert "drift_xy_max" in sc["push_2x"]["warn_only"]
  assert "drift_xy_max" not in sc["push_1x"]["warn_only"]
