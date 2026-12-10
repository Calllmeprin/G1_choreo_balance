"""CPU smoke test: does the Playground env build the kit's training layout?

Run with the Playground venv (it builds the real env, on CPU, 1 world, a
standing dummy motion; ~10 s). Use it right after editing a kit spec and
before spending GPU time:

  ROBOT=g1_23 PYTHONPATH=~/mujoco_playground-obsspec \
  MUJOCO_PLAYGROUND_LOCAL_DIR=~/mujoco_playground/.local \
  ~/mujoco_playground/.venv/bin/python tools/obs_spec_env_check.py \
      --spec robots/kits/rehearsal/B_g1_23_no_se_gravity_history.yaml

Checks: actor width == the plan's training width; every value finite over
50 steps; history slots really are [t-H, ..., t] term by term (checked on
last_action, the one term whose past values we control exactly); and, for
the export-only path, that the env's actor obs equals our default layout.
Exit 0 = OK.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from robots import obs_spec  # pylint: disable=wrong-import-position
from robots import robot_config  # pylint: disable=wrong-import-position


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--spec", required=True)
  p.add_argument("--robot", default=None)
  args = p.parse_args(argv)

  spec = robot_config._read_structured(args.spec) or {}  # pylint: disable=protected-access
  robot = obs_spec.robot_for_spec(spec, args.robot)
  robot_config.apply_playground_env(robot)        # G1_VARIANT before import
  plan = obs_spec.resolve(spec, robot, args.spec)
  print(plan.summary())
  path = os.path.join(tempfile.mkdtemp(), "obs_spec_train.json")
  with open(path, "w") as f:
    json.dump(plan.train_json(robot.nj), f)

  import torch  # pylint: disable=g-import-not-at-top
  from mujoco_playground.tasks.whole_body.tracking import task  # pylint: disable=g-import-not-at-top
  from reaf.simulation.torch import flat_scene as build  # pylint: disable=g-import-not-at-top

  # a 200-frame standing clip (the built-in dummy is 2 frames: resets every step)
  from mujoco_playground.tasks.whole_body.tracking import task_test  # pylint: disable=g-import-not-at-top
  npz = os.path.join(tempfile.mkdtemp(), "standing.npz")
  task_test._make_standing_motion_npz(npz, num_steps=200)  # pylint: disable=protected-access

  def make(obs_spec_path, se=True):
    cfg = task.g1_env(trajectory_path=npz, play=True, obs_spec_path=obs_spec_path,
                      has_state_estimation=se)
    cfg.sim.nworld, cfg.sim.xpu_device, cfg.sim.impl = 1, "cpu", "cpp"
    return build.build_env(cfg)

  ok = True
  env = make(path)
  x = env.reset().observation["policy"]
  print(f"[env] actor obs width {x.shape[-1]} (plan {plan.train_dim})")
  ok &= x.shape[-1] == plan.train_dim

  # last_action history: feed a known action sequence, read it back
  offs, off = {}, 0
  for name, h in plan.train_terms:
    offs[name] = (off, h)
    off += obs_spec.term_size(name, robot.nj) * (h + 1)
  torch.manual_seed(0)
  acts = []
  for _ in range(50):
    a = 0.05 * torch.randn(1, robot.nj)
    acts.append(a)
    ts = env.step({"action": a})
    x = ts.observation["policy"]
    ok &= bool(torch.isfinite(x).all())
    if int(ts.step_type) == 2:
      print("[env] episode ended during the check (standing clip should not)")
      ok = False
  if "last_action" in offs:
    o, h = offs["last_action"]
    got = x[0, o:o + robot.nj * (h + 1)].reshape(h + 1, robot.nj)
    want = torch.cat(acts[len(acts) - h - 1:], 0)          # oldest .. newest
    err = float((got - want).abs().max())
    print(f"[env] last_action history H={h}: max |slot - applied action| = {err:.1e}")
    ok &= err < 1e-5
  if plan.matches_default:
    ref = make("", plan.matches_default == "with_se").reset().observation["policy"]
    x0 = make(path).reset().observation["policy"]
    same = torch.allclose(ref, x0)
    print(f"[env] export-only path: spec env == default env: {same}")
    ok &= same
  print("OK" if ok else "FAILED")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
