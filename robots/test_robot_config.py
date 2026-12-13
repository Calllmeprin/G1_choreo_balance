"""Tests for robots/robot_config.py and the code that reads it.

  python -m pytest robots/ -v          # needs numpy + pyyaml
  (Playground cross-checks are skipped when mujoco_playground is missing.)

The g1_29 numbers asserted here are the ones the pipeline used before the
per-robot config existed: 29 joints, 36 CSV columns, 160/154 actor obs,
29 actions, 50 Hz. If one of these tests fails, behaviour changed.
"""

import copy
import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "pipeline"))
from robots import robot_config as rc  # pylint: disable=g-import-not-at-top,wrong-import-position

G1_29_JOINTS_FIRST_LAST = ("left_hip_pitch_joint", "right_wrist_yaw_joint")
# The six joints a G1 23-DoF does not have (waist roll/pitch, wrist pitch/yaw).
G1_23_DROPPED = {"waist_roll_joint", "waist_pitch_joint",
                 "left_wrist_pitch_joint", "left_wrist_yaw_joint",
                 "right_wrist_pitch_joint", "right_wrist_yaw_joint"}


@pytest.fixture(name="g1")
def fixture_g1():
  return rc.load("g1_29")


def _variant(tmp_path, g1, drop=frozenset(), **overrides):
  """Writes a modified copy of g1_29 as JSON (also tests the .json path)."""
  raw = copy.deepcopy(g1.raw)
  raw["joints"] = [j for j in raw["joints"] if j["name"] not in drop]
  raw.update(overrides)
  p = tmp_path / "variant.json"
  p.write_text(json.dumps(raw))
  return str(p)


# --- g1_29: identical to the pre-refactor constants --------------------------


def test_g1_29_shapes(g1):
  assert g1.nj == 29
  assert g1.action_dim == 29
  assert g1.csv_num_cols == 36
  assert g1.actor_obs_dim(True) == 160
  assert g1.actor_obs_dim(False) == 154
  assert g1.control_hz == 50.0 and g1.control_dt == pytest.approx(0.02)
  assert g1.env_id == "G1WholeBodyTracking"
  assert (g1.joint_names[0], g1.joint_names[-1]) == G1_29_JOINTS_FIRST_LAST


def test_g1_29_obs_layout_order(g1):
  names = [n for n, _ in g1.actor_obs_layout(True)]
  assert names == ["command", "motion_anchor_pos_b", "motion_anchor_ori_b",
                   "base_lin_vel", "base_ang_vel", "joint_pos_rel",
                   "joint_vel", "last_action"]
  no_se = [n for n, _ in g1.actor_obs_layout(False)]
  assert "motion_anchor_pos_b" not in no_se and "base_lin_vel" not in no_se


def test_g1_29_onnx_spec(g1):
  spec = g1.onnx_spec(True)
  assert spec["inputs"] == [{"name": "obs", "dtype": "float32", "shape": [1, 160]}]
  assert spec["outputs"] == [{"name": "actions", "dtype": "float32", "shape": [1, 29]}]
  assert g1.onnx_spec(False)["inputs"][0]["shape"] == [1, 154]


def test_g1_29_values_match_readme_table(g1):
  """Spot values documented in pipeline/README.md (rounded there)."""
  by = dict(zip(g1.joint_names, g1.action_scale))
  assert by["left_wrist_pitch_joint"] == pytest.approx(0.075, abs=1e-3)
  assert by["left_knee_joint"] == pytest.approx(0.351, abs=1e-3)
  kp = dict(zip(g1.joint_names, g1.kp))
  assert kp["left_knee_joint"] == pytest.approx(99.1, abs=0.1)
  for i, n in enumerate(g1.joint_names):  # action_scale = 0.25 * effort / kp
    assert g1.action_scale[i] == pytest.approx(0.25 * g1.effort_limit[i] / g1.kp[i])


def test_default_robot_comes_from_env(monkeypatch, tmp_path, g1):
  monkeypatch.delenv("ROBOT", raising=False)
  assert rc.load().name == "g1_29"
  p = _variant(tmp_path, g1, name="other")
  monkeypatch.setenv("ROBOT", p)
  assert rc.load().name == "other"


# --- size expressions and validation -----------------------------------------


@pytest.mark.parametrize("expr,want", [(3, 3), ("3", 3), ("nj", 23),
                                       ("2*nj", 46), ("nj*2", 46), ("2 * nj", 46)])
def test_eval_size(expr, want):
  assert rc.eval_size(expr, 23) == want


def test_eval_size_rejects_garbage():
  with pytest.raises(ValueError):
    rc.eval_size("nj+1", 23)


def test_23dof_variant_shapes(tmp_path, g1):
  """A 23-joint robot gets 23 actions, 30 CSV cols, 2*23+3+6+3+3+3*23 obs."""
  p = _variant(tmp_path, g1, drop=G1_23_DROPPED, name="g1_23_test",
               expected_actor_obs_dim=None)
  r = rc.load(p)
  assert (r.nj, r.action_dim, r.csv_num_cols) == (23, 23, 30)
  assert r.actor_obs_dim(True) == 130 and r.actor_obs_dim(False) == 124
  assert r.onnx_spec(False)["outputs"][0]["shape"] == [1, 23]


def test_stale_expected_obs_dim_is_caught(tmp_path, g1):
  # Dropping joints without updating expected_actor_obs_dim must fail loudly.
  p = _variant(tmp_path, g1, drop=G1_23_DROPPED)
  with pytest.raises(ValueError, match="actor obs dim"):
    rc.load(p)


def test_duplicate_joint_is_caught(tmp_path, g1):
  raw = copy.deepcopy(g1.raw)
  raw["joints"][1]["name"] = raw["joints"][0]["name"]
  p = tmp_path / "dup.json"
  p.write_text(json.dumps(raw))
  with pytest.raises(ValueError, match="duplicate"):
    rc.load(str(p))


# --- code that reads the config ----------------------------------------------


def test_prep_motion_uses_robot_width(tmp_path, g1):
  import prep_motion  # pylint: disable=g-import-not-at-top
  assert prep_motion.NUM_JOINTS == 29 and prep_motion.NUM_COLS == 36
  r23 = rc.load(_variant(tmp_path, g1, drop=G1_23_DROPPED,
                         expected_actor_obs_dim=None))
  clip = tmp_path / "c30.csv"
  np.savetxt(clip, np.zeros((5, 30)), delimiter=",")
  assert prep_motion.load_csv(str(clip), r23).shape == (5, 30)
  with pytest.raises(ValueError, match="36 columns"):
    prep_motion.load_csv(str(clip))  # default robot g1_29 wants 36


def test_prep_motion_cli_robot_flag(tmp_path, g1):
  import prep_motion  # pylint: disable=g-import-not-at-top
  p = _variant(tmp_path, g1, drop=G1_23_DROPPED, expected_actor_obs_dim=None)
  m = np.zeros((150, 30))
  m[:, 2] = 0.78
  m[:, 6] = 1.0
  clip = tmp_path / "c.csv"
  np.savetxt(clip, m, delimiter=",")
  out = str(tmp_path / "out")
  assert prep_motion.main([f"--input_csv={clip}", f"--out_dir={out}",
                           f"--robot={p}", "--lint_only"]) == 0
  with open(os.path.join(out, "lint.json")) as f:
    assert json.load(f)["ok"]


# --- cross-check with the Playground (only where it is installed) ------------


def _playground_or_skip():
  return pytest.importorskip("mujoco_playground.robots.g1.sim.device")


def test_g1_29_matches_playground_exactly(g1):
  _playground_or_skip()
  assert rc.check_against_playground(g1, tol=0.0) == []


def test_playground_check_detects_a_change(tmp_path, g1):
  _playground_or_skip()
  raw = copy.deepcopy(g1.raw)
  raw["joints"][3]["kp"] += 1.0
  p = tmp_path / "bad.json"
  p.write_text(json.dumps(raw))
  errs = rc.check_against_playground(rc.load(str(p)))
  assert any("kp differs" in e for e in errs)


def test_deploy_spec_identical_to_pre_refactor(g1):
  """deploy_spec() from the config == the dict the old code built from the
  Playground constants (old code path re-implemented inline below)."""
  g1dev = _playground_or_skip()
  import export_policy  # pylint: disable=g-import-not-at-top
  from reaf.simulation.torch import mujoco_types  # pylint: disable=g-import-not-at-top

  kp, kd, eff = {}, {}, {}
  for grp in g1dev.G1_ACTUATOR_GROUPS:
    for n in mujoco_types.match_names(grp.target_names_expr, g1dev.JOINT_NAMES):
      kp[n], kd[n], eff[n] = grp.stiffness, grp.damping, grp.effort_limit
  old = {
      "joint_names": list(g1dev.JOINT_NAMES),
      "default_joint_pos": list(g1dev.KNEES_BENT_JOINT_POS),
      "action_scale": list(g1dev.ACTION_SCALE_VECTOR),
      "kp": [kp[n] for n in g1dev.JOINT_NAMES],
      "kd": [kd[n] for n in g1dev.JOINT_NAMES],
      "effort_limit": [eff[n] for n in g1dev.JOINT_NAMES],
  }
  for se, width in ((True, 160), (False, 154)):
    new = export_policy.deploy_spec(g1, 0.02, width, se)
    for k, v in old.items():
      assert new[k] == v, k
    assert new["obs_width_expected"] == width
    assert new["config_vs_playground_mismatches"] == []


def test_matches_a_real_deploy_spec_from_before(g1):
  """If a deploy_spec.json written by the pre-refactor exporter is on this
  machine (runs/ is gitignored), the config must reproduce it."""
  runs = os.path.join(REPO, "runs")
  specs = []
  for root, _, files in os.walk(runs) if os.path.isdir(runs) else []:
    if "deploy_spec.json" in files:
      specs.append(os.path.join(root, "deploy_spec.json"))
  if not specs:
    pytest.skip("no deploy_spec.json from an earlier export on this machine")
  for path in specs:
    with open(path) as f:
      old = json.load(f)
    if old.get("robot", g1.name) != g1.name:
      continue  # an export for another robot (g1_23, r1)
    se = old.get("has_state_estimation", True)
    assert old["joint_names"] == g1.joint_names
    for k in ("default_joint_pos", "action_scale", "kp", "kd", "effort_limit"):
      assert old[k] == getattr(g1, k), (path, k)
    assert old["obs_width_expected"] == g1.actor_obs_dim(se)
    assert [(t["term"], t["size"]) for t in old["obs_layout"]] == \
        g1.actor_obs_layout(se, labels=True), path
