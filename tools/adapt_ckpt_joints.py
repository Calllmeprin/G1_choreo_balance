"""Adapt an rsl_rl training checkpoint to another robot config's joint list.

Checkpoint-level analogue of tools/adapt_onnx_joints.py, for WARM STARTING a
training run on a robot with more joints (e.g. r1 24 DoF -> r1_26 = r1 + head
pitch/yaw). The adapted checkpoint can be passed to pipeline/new_clip.sh as
init_ckpt; train.py loads actor + optimizer + iteration and re-initialises the
critic.

Actor:
  * first layer: the source's input columns are moved to the target obs
    positions of the same quantity (joint terms by joint name, other terms as
    they are); input columns of new obs entries are ZERO, so at load time the
    adapted actor returns exactly the source actions on the shared joints.
  * obs normaliser: copied for shared entries, mean 0 / var 1 for new ones.
  * last layer: rows of new joints get weight 0 and bias 0 -> action 0
    (hold default position), same as the ONNX wrapper does.
  * action std: new joints get the mean of the source std.
Optimizer (Adam): moments of the adapted actor tensors are re-laid out the
same way (zeros for new entries); critic moments are dropped so Adam
re-initialises them (the critic itself is re-initialised by train.py; its obs
width changes with the joint count).

  python tools/adapt_ckpt_joints.py --ckpt runs/x/train/model_2999.pt \
      --from_robot r1 --to_robot r1_26 --out runs/x_as_r1_26/model_2999.pt

Requires torch (run with the Playground venv python).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)
from robots import robot_config  # pylint: disable=wrong-import-position
from adapt_onnx_joints import obs_index_map  # pylint: disable=wrong-import-position


def _act_index(src, dst) -> np.ndarray:
  return np.asarray([dst.joint_names.index(j) for j in src.joint_names])


def adapt_actor(sd: dict, src, dst, has_se: bool) -> tuple[dict, dict]:
  """Returns (new actor state dict, {key: (kind, idx, new_shape)} for moments)."""
  oi = torch.as_tensor(obs_index_map(src, dst, has_se))
  ai = torch.as_tensor(_act_index(src, dst))
  n_obs, n_act = dst.actor_obs_dim(has_se), dst.nj
  w_src = sd["mlp.0.weight"].shape[1]
  if w_src != src.actor_obs_dim(has_se):
    raise SystemExit(f"actor obs width {w_src} != {src.name} "
                     f"{src.actor_obs_dim(has_se)} (wrong --from_robot/--no_se?)")
  last = max(int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight"))
  out, layout = dict(sd), {}

  def put_cols(t, fill):  # (..., n_src_obs) -> (..., n_obs)
    new = torch.full((*t.shape[:-1], n_obs), fill, dtype=t.dtype)
    new[..., oi] = t
    return new

  def put_rows(t, fill):  # (n_src_act, ...) -> (n_act, ...)
    new = torch.full((n_act, *t.shape[1:]), fill, dtype=t.dtype)
    new[ai] = t
    return new

  out["mlp.0.weight"] = put_cols(sd["mlp.0.weight"], 0.0)
  layout["mlp.0.weight"] = ("cols", oi, out["mlp.0.weight"].shape)
  for k, fill in (("obs_normalizer._mean", 0.0), ("obs_normalizer._var", 1.0),
                  ("obs_normalizer._std", 1.0)):
    if k in sd:
      out[k] = put_cols(sd[k], fill)
  for k in (f"mlp.{last}.weight", f"mlp.{last}.bias"):
    out[k] = put_rows(sd[k], 0.0)
    layout[k] = ("rows", ai, out[k].shape)
  for k in ("distribution.std_param", "distribution.log_std_param", "std", "log_std"):
    if k in sd:
      out[k] = put_rows(sd[k], float(sd[k].mean()))
      layout[k] = ("rows", ai, out[k].shape)
  return out, layout


def adapt_optimizer(opt: dict, old_actor: dict, layout: dict) -> dict:
  """Actor params come first in the optimizer, in actor state-dict order of
  the trainable tensors (verified by shape)."""
  params = opt["param_groups"][0]["params"]
  actor_keys = [k for k in old_actor if not k.startswith("obs_normalizer")]
  state = {}
  for pid, key in zip(params, actor_keys):
    st = opt["state"].get(pid)
    if st is None:
      continue
    if tuple(st["exp_avg"].shape) != tuple(old_actor[key].shape):
      raise SystemExit(f"optimizer param {pid} shape {tuple(st['exp_avg'].shape)}"
                       f" != actor {key} {tuple(old_actor[key].shape)}")
    st = dict(st)
    if key in layout:
      kind, idx, shape = layout[key]
      for m in ("exp_avg", "exp_avg_sq"):
        new = torch.zeros(shape, dtype=st[m].dtype)
        if kind == "cols":
          new[..., idx] = st[m]
        else:
          new[idx] = st[m]
        st[m] = new
    state[pid] = st
  # Critic moments (params after the actor's) are dropped: Adam re-inits them.
  return {"state": state, "param_groups": opt["param_groups"]}


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--ckpt", required=True)
  p.add_argument("--from_robot", required=True)
  p.add_argument("--to_robot", required=True)
  p.add_argument("--out", required=True)
  p.add_argument("--no_se", action="store_true", help="trained with NO_SE=1")
  args = p.parse_args()
  src, dst = robot_config.load(args.from_robot), robot_config.load(args.to_robot)
  has_se = not args.no_se
  ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
  actor, layout = adapt_actor(ck["actor_state_dict"], src, dst, has_se)
  opt = adapt_optimizer(ck["optimizer_state_dict"], ck["actor_state_dict"], layout)

  # Equivalence: on shared entries the adapted actor gives the source actions.
  def mlp(sd, x):
    x = (x - sd["obs_normalizer._mean"]) / (sd["obs_normalizer._std"] + 1e-2)
    i = 0
    while f"mlp.{i}.weight" in sd:
      x = x @ sd[f"mlp.{i}.weight"].T + sd[f"mlp.{i}.bias"]
      if f"mlp.{i + 2}.weight" in sd:
        x = torch.nn.functional.elu(x)
      i += 2
    return x
  g = torch.Generator().manual_seed(0)
  x_dst = torch.randn(64, dst.actor_obs_dim(has_se), generator=g)
  oi = torch.as_tensor(obs_index_map(src, dst, has_se))
  ai = torch.as_tensor(_act_index(src, dst))
  a_src = mlp(ck["actor_state_dict"], x_dst[:, oi])
  a_dst = mlp(actor, x_dst)
  extra = [i for i in range(dst.nj) if i not in set(ai.tolist())]
  err = float((a_dst[:, ai] - a_src).abs().max())
  extra_max = float(a_dst[:, extra].abs().max()) if extra else 0.0
  print(f"equivalence: max |a_dst - a_src| = {err:.2e}, max |extra action| = {extra_max:.2e}")
  if err > 1e-4 or extra_max > 0:
    raise SystemExit("adapted actor does not match the source")

  out = dict(ck)
  out["actor_state_dict"] = actor
  out["optimizer_state_dict"] = opt
  out["infos"] = {**(ck.get("infos") or {}),
                  "adapted_from": f"{os.path.abspath(args.ckpt)} ({src.name}->{dst.name})"}
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  torch.save(out, args.out)
  print(f"wrote {args.out}: actor obs {actor['mlp.0.weight'].shape[1]}, act "
        f"{dst.nj}; new joints {[dst.joint_names[i] for i in extra]}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
