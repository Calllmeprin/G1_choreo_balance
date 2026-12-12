"""Checks that DR action/obs delay really changes the env (not a silent no-op).

  cd $MJP_DIR && ROBOT=r1 DR_DELAY_MAX_S=0.04 $PY <repo>/pipeline/check_delay_dr.py <ref.npz> [nworld]

Builds the tracking env twice (play mode, same seed, same action sequence):
without DR and with DR=delay,obsdelay. Prints the per-world lag histogram of
every DelayBuffer, checks lags are resampled on reset, and that the policy
observation differs between the two envs. Exits 1 on any failed check.
"""
import gc
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch  # pylint: disable=g-import-not-at-top

from robots import robot_config  # pylint: disable=g-import-not-at-top
robot_config.apply_playground_env(robot_config.load())

import dr  # pylint: disable=g-import-not-at-top
from mujoco_playground._src.rl import env_registry  # pylint: disable=g-import-not-at-top
from reaf.simulation.torch import flat_scene  # pylint: disable=g-import-not-at-top
from reaf.simulation.torch._src.common import delay_buffer  # pylint: disable=g-import-not-at-top


def build(motion, nworld, comps):
  entry = env_registry.get(robot_config.load().env_id)
  cfg = entry.env_cfg_fn(trajectory_path=motion, episode_length_secs=5.0,
                         play=True, enable_ghost=False)
  cfg.sim.nworld, cfg.sim.xpu_device, cfg.sim.impl = nworld, "cuda:0", "warp"
  dr.apply(cfg, comps)
  return flat_scene.build_env(cfg)


def rollout(env, nworld, nact, steps=25):
  torch.manual_seed(0)
  acts = [0.5 * torch.randn(nworld, nact, device="cuda:0") for _ in range(steps)]
  ts = env.reset()
  obs = []
  for a in acts:
    ts = env.step({"action": a})
    obs.append(_policy_obs(ts).clone())
  return torch.stack(obs)


def _policy_obs(ts):
  o = ts.observation if hasattr(ts, "observation") else ts[0]
  return o["policy"] if isinstance(o, dict) else o


def main():
  motion = sys.argv[1]
  nworld = int(sys.argv[2]) if len(sys.argv) > 2 else 64
  comps = dr.parse_spec("delay,obsdelay")
  print("describe:", dr.describe(comps))
  base = build(motion, nworld, ())
  nact = len(__import__("mujoco_playground.robots.g1.sim.device",
                        fromlist=["x"]).JOINT_NAMES)
  o0 = rollout(base, nworld, nact)
  del base
  env = build(motion, nworld, comps)
  bufs = [o for o in gc.get_objects() if isinstance(o, delay_buffer.DelayBuffer)]
  ok = True
  for b in bufs:
    lags1 = b._lags.clone()  # pylint: disable=protected-access
    print(f"buffer lag range [{b.min_lag},{b.max_lag}] substeps; hist",
          torch.bincount(lags1, minlength=b.max_lag + 1).tolist())
    b.reset(None)
    resampled = not torch.equal(lags1, b._lags)  # pylint: disable=protected-access
    print("  resampled on reset:", resampled)
    ok &= resampled and int(lags1.min()) == b.min_lag and int(lags1.max()) == b.max_lag
  want = 1 + 4  # 1 action buffer + 4 obs keys (joint_pos, joint_vel, ang, lin)
  print(f"{len(bufs)} delay buffers (want {want})")
  ok &= len(bufs) == want
  o1 = rollout(env, nworld, nact)
  diff = (o1 - o0).abs().mean(dim=(1, 2))
  print("mean |obs_dr - obs_nodr| per step:", [round(float(x), 4) for x in diff[:10]], "...")
  ok &= bool(diff[5:].mean() > 1e-3)
  print("CHECK", "PASS" if ok else "FAIL")
  sys.exit(0 if ok else 1)


if __name__ == "__main__":
  main()
