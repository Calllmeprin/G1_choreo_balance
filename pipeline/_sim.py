"""Shared helpers: build the G1 tracking env + a policy from a checkpoint.

We reuse `_build_env` from eval/benchmark.py so the render and export scripts
see EXACTLY the env the benchmark sees (play mode, same push mechanism).
Re-implementing it would be a second source of truth, which is how
"the video looks different from the numbers" bugs happen.

All heavy imports are inside functions: importing this module is cheap.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from typing import Any

# eval/ is not a package, so put it on the path to import benchmark.py.
_EVAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval")
if _EVAL_DIR not in sys.path:
  sys.path.insert(0, _EVAL_DIR)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from robots import robot_config  # pylint: disable=g-import-not-at-top,wrong-import-position

# Playground env id of the robot selected by $ROBOT (g1_29: G1WholeBodyTracking).
_ROBOT = robot_config.load()
robot_config.apply_playground_env(_ROBOT)  # before any mujoco_playground import
ENV_ID = _ROBOT.env_id


@dataclasses.dataclass
class Loaded:
  env: Any        # reaf flat_scene Environment (raw)
  vec: Any        # RslRlVecEnvWrapper around env
  runner: Any     # rsl_rl OnPolicyRunner with the checkpoint loaded
  policy: Any     # inference callable obs -> actions
  device: str
  control_dt: float


def load(
    motion: str,
    checkpoint_path: str,
    device: str = "cpu",
    impl: str | None = None,
    episode_secs: float = 10.0,
    push_scale: float = 0.0,
    nworld: int = 1,
    env_id: str | None = None,
) -> Loaded:
  """Builds env (play mode) + runner, loads the checkpoint, returns both.

  impl defaults to `cpp` on CPU and `warp` otherwise, mirroring benchmark.py
  (the Playground registry would silently pick warp even on CPU).
  """
  import benchmark  # eval/benchmark.py  # pylint: disable=g-import-not-at-top
  from mujoco_playground._src import xpu  # pylint: disable=g-import-not-at-top
  from mujoco_playground._src.rl import env_registry  # pylint: disable=g-import-not-at-top
  from mujoco_playground._src.rl.rsl_rl import checkpoint  # pylint: disable=g-import-not-at-top
  from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper  # pylint: disable=g-import-not-at-top
  from rsl_rl import runners as rsl_runners  # pylint: disable=g-import-not-at-top

  # --- Device + backend selection (same rule as the benchmark). ---
  device_str = xpu.resolve_device(device)
  impl = impl or ("cpp" if str(device_str).startswith("cpu") else "warp")
  if impl == "cpp":
    nworld = 1  # the CPU backend runs a single world

  # --- Env: play=True -> no obs noise, start at frame 0; pushes optional. ---
  entry = env_registry.get(env_id or ENV_ID)
  agent_cfg = entry.runner_cfg
  agent_cfg.nworld = nworld
  env = benchmark._build_env(  # pylint: disable=protected-access
      entry, nworld, device_str, impl, motion, episode_secs, push_scale
  )
  vec = vecenv_wrapper.RslRlVecEnvWrapper(
      env, clip_actions=agent_cfg.clip_actions,
      cfg=entry.runner_cfg.vecenv_wrapper_cfg,
  )

  # --- Runner + checkpoint: actor weights AND its obs normalizer. ---
  runner = rsl_runners.OnPolicyRunner(
      vec, dataclasses.asdict(agent_cfg), device=device_str
  )
  runner.load(checkpoint.read_checkpoint(checkpoint_path),
              map_location=device_str)
  policy = runner.get_inference_policy(device=device_str)
  return Loaded(env, vec, runner, policy, str(device_str),
                float(env.device_layer.control_timestep))
