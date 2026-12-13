"""Tests for robots/obs_spec.py and tools/onnx_io_adapter.py (CPU, no simulator).

  ~/src/G1_choreo_balance/.venv-tools/bin/python -m pytest tools/test_obs_spec.py -v

The key test (`test_kit_semantics`) does NOT reuse the plan's index logic: it
simulates what the organizer's code would put in the kit vector from physical
quantities (q, qdot, gyro, ...) using the kit's documented conventions, builds
what OUR env would produce from the same quantities, and checks that the
compiled adapter maps one onto the other exactly.
"""

import copy
import json
import glob
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..")
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
from robots import obs_spec  # pylint: disable=wrong-import-position
from robots import robot_config  # pylint: disable=wrong-import-position

KITS = sorted(glob.glob(os.path.join(REPO, "robots", "kits", "rehearsal", "*.yaml")))
EXAMPLE = os.path.join(REPO, "robots", "starter_kit_example_g1_29.yaml")


def _read(p):
  return robot_config._read_structured(p)  # pylint: disable=protected-access


# --- an independent model of "physics -> our obs" and "physics -> kit obs" ----


def _random_frame(rng, nj):
  """One time step of physical quantities, all in OUR joint order."""
  q = rng.normal(size=4)
  q /= np.linalg.norm(q)
  return {
      "q": rng.normal(size=nj), "qd": rng.normal(size=nj),
      "a_ours": rng.normal(size=nj),               # last policy output, our convention
      "ref_q": rng.normal(size=nj), "ref_qd": rng.normal(size=nj),
      "anchor_pos": rng.normal(size=3), "anchor_ori": rng.normal(size=6),
      "lin_vel": rng.normal(size=3), "ang_vel": rng.normal(size=3),
      "gravity": rng.normal(size=3), "quat_wxyz": q,
  }


def _ours(name, fr, robot):
  d = np.asarray(robot.default_joint_pos)
  return {
      "command": np.concatenate([fr["ref_q"], fr["ref_qd"]]),
      "motion_anchor_pos_b": fr["anchor_pos"], "motion_anchor_ori_b": fr["anchor_ori"],
      "base_lin_vel": fr["lin_vel"], "base_ang_vel": fr["ang_vel"],
      "joint_pos_rel": fr["q"] - d, "joint_vel": fr["qd"], "last_action": fr["a_ours"],
      "projected_gravity": fr["gravity"], "base_quat": fr["quat_wxyz"],
      "ref_joint_pos": fr["ref_q"], "ref_joint_vel": fr["ref_qd"], "joint_pos_abs": fr["q"],
  }[name]


def _kit_conventions(spec, robot):
  nj = robot.nj
  order = spec.get("joint_order") or robot.joint_names
  k2o = np.array([robot.joint_names.index(j) for j in order])
  def to_ours(v):
    out = np.empty(nj)
    out[k2o] = np.broadcast_to(np.asarray(v, float), (nj,))
    return out
  kdef = (to_ours(spec["default_joint_pos"]) if spec.get("default_joint_pos") is not None
          else np.asarray(robot.default_joint_pos))
  act = spec.get("action") or {}
  kscale = (to_ours(act["scale"]) if act.get("scale") is not None
            else np.asarray(robot.action_scale))
  return k2o, kdef, kscale, act.get("type") or "joint_position_offset"


def _kit_term(o, fr, spec, robot):
  """What the organizer's code puts in for kit term `o` (kit order, scaled)."""
  k2o, kdef, kscale, atype = _kit_conventions(spec, robot)
  ours = o.get("ours") or obs_spec.ALIASES[o["name"]]
  if ours == obs_spec.IGNORE:
    return np.full(int(o["dim"]), 1e3)               # junk the policy must not read
  odef, oscale = np.asarray(robot.default_joint_pos), np.asarray(robot.action_scale)
  if ours == "joint_pos_rel":
    v = (fr["q"] - kdef)[k2o]
  elif ours == "last_action":
    q_target = odef + oscale * fr["a_ours"]
    v = ((q_target - kdef) / kscale if atype == "joint_position_offset" else q_target)[k2o]
  elif ours == "base_quat":
    q = fr["quat_wxyz"]
    v = q[[1, 2, 3, 0]] if o.get("quat_order") == "xyzw" else q
  elif obs_spec.TERMS[ours]["joint_blocks"]:
    raw = _ours(ours, fr, robot)
    v = np.concatenate([blk[k2o] for blk in np.split(raw, obs_spec.TERMS[ours]["joint_blocks"])])
  else:
    v = _ours(ours, fr, robot)
  return v * np.broadcast_to(np.asarray(o.get("scale", 1.0), float), v.shape)


def _build_vectors(spec, robot, frames):
  """frames[age] -> (kit vector, our training vector)."""
  layout = spec.get("history_layout") or "term_major"
  newest_first = spec.get("history_order") == "newest_first"
  dh = int(spec.get("history") or 0)
  hist = lambda o: int(o.get("history", dh) or 0)
  ages = lambda h: list(range(h + 1)) if newest_first else list(range(h, -1, -1))
  obs = spec["observations"]
  kit = []
  if layout == "term_major":
    for o in obs:
      for a in ages(hist(o)):
        kit.append(_kit_term(o, frames[a], spec, robot))
  else:
    for a in ages(hist(obs[0])):
      for o in obs:
        kit.append(_kit_term(o, frames[a], spec, robot))
  plan = obs_spec.resolve(spec, robot)
  train = []
  for name, h in plan.train_terms:            # env: term-major, oldest first
    for a in range(h, -1, -1):
      train.append(_ours(name, frames[a], robot))
  return np.concatenate(kit), np.concatenate(train), plan


@pytest.mark.parametrize("path", KITS + [EXAMPLE], ids=os.path.basename)
def test_kit_semantics(path):
  spec = _read(path)
  robot = obs_spec.robot_for_spec(spec, None if spec.get("our_robot") else "g1_29")
  rng = np.random.default_rng(1)
  frames = [_random_frame(rng, robot.nj) for _ in range(8)]
  x_kit, x_train, plan = _build_vectors(spec, robot, frames)
  assert x_kit.shape == (plan.kit_dim,)
  assert x_train.shape == (plan.train_dim,)
  np.testing.assert_allclose(plan.apply_obs(x_kit), x_train, atol=1e-9)
  # actions: our output a_o -> what the kit expects, from q_target equality
  a_o = rng.normal(size=robot.nj)
  k2o, kdef, kscale, atype = _kit_conventions(spec, robot)
  q_target = np.asarray(robot.default_joint_pos) + np.asarray(robot.action_scale) * a_o
  want = ((q_target - kdef) / kscale if atype == "joint_position_offset" else q_target)[k2o]
  np.testing.assert_allclose(plan.apply_act(a_o), want, atol=1e-9)


def test_expected_paths():
  plans = {os.path.basename(p)[0]: obs_spec.load_plan(p) for p in KITS}
  assert not plans["A"].retrain_needed and plans["A"].matches_default == "with_se"
  assert plans["B"].retrain_needed and plans["C"].retrain_needed
  # D = fake kit V1: command split into ref_joint_pos + ref_joint_vel must
  # still reuse default-layout checkpoints (was RETRAIN before 11 Dec).
  assert not plans["D"].retrain_needed and plans["D"].matches_default == "with_se"
  assert plans["E"].retrain_needed
  ex = obs_spec.load_plan(EXAMPLE, "g1_29")
  assert np.array_equal(ex.obs_perm, np.arange(160))
  assert np.allclose(ex.obs_mul, 1) and np.allclose(ex.obs_add, 0)
  assert np.array_equal(ex.act_perm, np.arange(29))


def test_no_se_subset_reuses_no_se_checkpoints():
  spec = copy.deepcopy(_read(EXAMPLE))
  spec["observations"] = [o for o in spec["observations"]
                          if o["name"] not in ("motion_anchor_pos_b", "base_lin_vel")]
  spec["onnx"]["inputs"][0]["shape"] = [1, 154]
  plan = obs_spec.resolve(spec, robot_config.load("g1_29"))
  assert plan.matches_default == "without_se" and plan.train_dim == 154


def test_train_json_clip_in_raw_units():
  plan = obs_spec.load_plan(KITS[1])         # B: joint_vel scale 0.05 clip +-100
  tj = plan.train_json(23)
  jv = next(t for t in tj["actor_terms"] if t["name"] == "joint_vel")
  assert jv["history"] == 4
  assert np.allclose(jv["clip_min"], -2000) and np.allclose(jv["clip_max"], 2000)
  assert tj["train_dim"] == plan.train_dim == 427


@pytest.mark.parametrize("mutate,msg", [
    (lambda s: s.update(joint_order=s["joint_order"][:-1] + ["head_yaw_joint"]), "joint SET"),
    (lambda s: s["observations"].append({"name": "foot_contact", "dim": 2}), "unknown"),
    (lambda s: s["observations"].__setitem__(0, {"name": "base_ang_vel", "dim": 4}), "dim 4"),
    (lambda s: s["onnx"]["inputs"][0].__setitem__("shape", [1, 999]), "width 999"),
    (lambda s: s.update(control_hz=100), "control_hz"),
    (lambda s: s["action"].update(type="torque"), "torque"),
    (lambda s: s["observations"].append({"name": "gyro", "dim": 3}), "both map"),
    (lambda s: s.update(history_layout="frame_major",
                        observations=[dict(o, history=1) if i == 0 else o
                                      for i, o in enumerate(s["observations"])]),
     "frame_major"),
])
def test_errors(mutate, msg):
  spec = copy.deepcopy(_read(KITS[0]))
  mutate(spec)
  with pytest.raises(obs_spec.SpecError, match=msg):
    obs_spec.resolve(spec, robot_config.load("g1_23"))


def test_cli(tmp_path):
  out = tmp_path / "o.json"
  assert obs_spec.main(["compile", f"--spec={KITS[2]}", f"--out={out}"]) == 0
  assert out.exists()
  assert obs_spec.main(["plan", "--spec=/nonexistent.yaml"]) == 2


# --- ONNX adapter -------------------------------------------------------------


@pytest.mark.parametrize("path", KITS, ids=os.path.basename)
def test_onnx_adapter_end_to_end(tmp_path, path):
  pytest.importorskip("onnxruntime")
  import onnx_io_adapter  # pylint: disable=g-import-not-at-top
  import validate_onnx  # pylint: disable=g-import-not-at-top
  from test_tools import _mlp_onnx  # pylint: disable=g-import-not-at-top
  plan = obs_spec.load_plan(path)
  src = _mlp_onnx(tmp_path / "train.onnx", plan.train_dim, len(plan.act_perm))
  out = str(tmp_path / plan.file_name)
  err = onnx_io_adapter.adapt_file(src, plan, out)
  assert err < 1e-5
  # the delivered file passes the kit's own ONNX checks
  res, _ = validate_onnx.validate(out, validate_onnx.spec_from_args(path, None, False),
                                  n_latency=50)
  assert not res.failed, [r for r in res.rows if r["status"] == "FAIL"]


def test_onnx_adapter_rejects_wrong_width(tmp_path):
  pytest.importorskip("onnxruntime")
  import onnx_io_adapter  # pylint: disable=g-import-not-at-top
  from test_tools import _mlp_onnx  # pylint: disable=g-import-not-at-top
  plan = obs_spec.load_plan(KITS[1])
  src = _mlp_onnx(tmp_path / "t.onnx", 130, 23)      # default layout, but B needs 427
  with pytest.raises(ValueError, match="427"):
    onnx_io_adapter.adapt_file(src, plan, str(tmp_path / "o.onnx"))


def test_warm_start_check_catches_same_width_layout_swap(tmp_path):
  """Two layouts of equal width load without a shape error: the guard must
  still refuse a warm start across them (new_clip.sh calls warmcheck)."""
  robot = robot_config.load("g1_23")
  base = _read(os.path.join(REPO, "robots", "kits", "rehearsal", "D_g1_23_split_command_v1.yaml"))
  swap = copy.deepcopy(base)                    # base_lin_vel (3) -> projected_gravity (3)
  for o in swap["observations"]:
    if o["name"] == "base_lin_vel":
      o["name"], o["ours"] = "projected_gravity", "projected_gravity"
  runs = {}
  for name, spec in (("default_like", base), ("swapped", swap)):
    run = tmp_path / name
    (run / "train").mkdir(parents=True)
    (run / "train" / "model_99.pt").write_bytes(b"")
    plan = obs_spec.resolve(spec, robot, name)
    (run / "obs_spec_train.json").write_text(json.dumps(plan.train_json(robot.nj)))
    runs[name] = run
  assert obs_spec.resolve(swap, robot).train_dim == obs_spec.resolve(base, robot).train_dim
  ck = lambda n: str(runs[n] / "train" / "model_99.pt")
  js = lambda n: str(runs[n] / "obs_spec_train.json")
  assert obs_spec.warm_start_check(ck("swapped"), js("swapped"), robot) is None
  assert obs_spec.warm_start_check(ck("swapped"), None, robot)            # kit ckpt, no KIT_SPEC
  assert obs_spec.warm_start_check(ck("swapped"), js("default_like"), robot)
  # D compiles to our default layout: default checkpoints stay warm-startable
  assert obs_spec.warm_start_check(ck("default_like"), None, robot) is None
