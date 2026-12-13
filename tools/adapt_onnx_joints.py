"""Re-wire a trained policy ONNX to another robot config's joint list.

Use case: a policy trained for `r1` (24 joints) must be delivered with the
`r1_26` interface (24 + head pitch/yaw) and there is no time to retrain. The
new graph

  1. takes the TARGET robot's observation vector,
  2. gathers the entries the trained policy knows (joint terms by joint name,
     other terms as they are) -> the SOURCE observation,
  3. runs the unchanged policy,
  4. scatters its actions into the target's joint order; joints the source
     does not have get action 0, i.e. they hold their default position.

Nothing is retrained and no weights change: on matching inputs the adapted
model returns exactly the source model's actions (checked below).

  python tools/adapt_onnx_joints.py --onnx runs/x/export/policy.onnx \
      --from_robot r1 --to_robot r1_26 --out runs/x/export_r1_26/policy.onnx
  python tools/validate_onnx.py --onnx runs/x/export_r1_26/policy.onnx --robot r1_26

Requires: numpy, onnx, onnxruntime (tools/requirements-tools.txt).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from robots import robot_config  # pylint: disable=wrong-import-position

# Obs terms whose size is a multiple of nj and that are laid out per joint.
# command = [ref joint_pos (nj), ref joint_vel (nj)].
_JOINT_TERMS = {"command": 2, "joint_pos_rel": 1, "joint_vel": 1, "last_action": 1}


def obs_index_map(src: robot_config.RobotConfig, dst: robot_config.RobotConfig,
                  has_se: bool) -> np.ndarray:
  """For each source obs entry, the index of the same quantity in dst obs."""
  dst_off, off = {}, 0
  for name, size in dst.actor_obs_layout(has_se):
    dst_off[name] = (off, size)
    off += size
  idx = []
  for name, size in src.actor_obs_layout(has_se):
    if name not in dst_off:
      raise ValueError(f"obs term {name} missing in {dst.name}")
    d0, dsize = dst_off[name]
    if name in _JOINT_TERMS:
      blocks = _JOINT_TERMS[name]
      for b in range(blocks):
        for j in src.joint_names:
          if j not in dst.joint_names:
            raise ValueError(f"{dst.name} has no joint {j}")
          idx.append(d0 + b * dst.nj + dst.joint_names.index(j))
    else:
      if size != dsize:
        raise ValueError(f"term {name}: size {size} vs {dsize}")
      idx.extend(range(d0, d0 + size))
  return np.asarray(idx, dtype=np.int64)


def adapt(model: onnx.ModelProto, src, dst, has_se: bool) -> onnx.ModelProto:
  g = model.graph
  in_name, out_name = g.input[0].name, g.output[0].name
  gather_idx = obs_index_map(src, dst, has_se)
  # action scatter as a matrix: a_dst = a_src @ M  (M: nj_src x nj_dst, 0/1)
  m = np.zeros((src.nj, dst.nj), dtype=np.float32)
  for i, j in enumerate(src.joint_names):
    m[i, dst.joint_names.index(j)] = 1.0

  inner_in, inner_out = "src_obs", "src_actions"
  for node in g.node:
    node.input[:] = [inner_in if x == in_name else x for x in node.input]
    node.output[:] = [inner_out if x == out_name else x for x in node.output]
  g.initializer.extend([
      numpy_helper.from_array(gather_idx, "adapt_obs_idx"),
      numpy_helper.from_array(m, "adapt_act_map"),
  ])
  pre = helper.make_node("Gather", [in_name, "adapt_obs_idx"], [inner_in],
                         axis=1, name="adapt_gather_obs")
  post = helper.make_node("MatMul", [inner_out, "adapt_act_map"], [out_name],
                          name="adapt_scatter_actions")
  nodes = [pre] + list(g.node) + [post]
  del g.node[:]
  g.node.extend(nodes)

  def set_dim(vi, width):
    vi.type.tensor_type.shape.dim[1].dim_value = width
  set_dim(g.input[0], dst.actor_obs_dim(has_se))
  set_dim(g.output[0], dst.nj)
  del g.value_info[:]
  model.doc_string = (f"{model.doc_string} | adapted {src.name}->{dst.name} by"
                      " tools/adapt_onnx_joints.py (extra joints hold default)")
  return model


def main() -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--onnx", required=True)
  p.add_argument("--from_robot", required=True)
  p.add_argument("--to_robot", required=True)
  p.add_argument("--out", required=True)
  p.add_argument("--no_se", action="store_true",
                 help="policy was trained with NO_SE=1")
  args = p.parse_args()
  src = robot_config.load(args.from_robot)
  dst = robot_config.load(args.to_robot)
  has_se = not args.no_se
  model = onnx.load(args.onnx)
  w_src = model.graph.input[0].type.tensor_type.shape.dim[1].dim_value
  if w_src != src.actor_obs_dim(has_se):
    raise SystemExit(f"{args.onnx}: obs width {w_src} != {src.name}"
                     f" {src.actor_obs_dim(has_se)} (wrong --from_robot/--no_se?)")
  original = onnx.load(args.onnx)
  model = adapt(model, src, dst, has_se)
  onnx.checker.check_model(model)
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  onnx.save_model(model, args.out, save_as_external_data=False)

  # Equivalence check on random inputs.
  import onnxruntime as ort  # pylint: disable=g-import-not-at-top
  s_src = ort.InferenceSession(original.SerializeToString())
  s_dst = ort.InferenceSession(args.out)
  idx = obs_index_map(src, dst, has_se)
  rng = np.random.default_rng(0)
  worst = 0.0
  for _ in range(64):
    x_dst = rng.normal(size=(1, dst.actor_obs_dim(has_se))).astype(np.float32)
    a_src = s_src.run(None, {original.graph.input[0].name: x_dst[:, idx]})[0]
    a_dst = s_dst.run(None, {model.graph.input[0].name: x_dst})[0]
    for i, j in enumerate(src.joint_names):
      worst = max(worst, float(abs(a_dst[0, dst.joint_names.index(j)] - a_src[0, i])))
    extra = [dst.joint_names.index(j) for j in dst.joint_names
             if j not in src.joint_names]
    worst = max(worst, float(np.abs(a_dst[0, extra]).max()) if extra else 0.0)
  print(f"[adapt] {src.name} ({src.actor_obs_dim(has_se)} obs, {src.nj} act) ->"
        f" {dst.name} ({dst.actor_obs_dim(has_se)} obs, {dst.nj} act);"
        f" extra joints {[j for j in dst.joint_names if j not in src.joint_names]}"
        f" hold default; max |diff| vs original = {worst:.2e}")
  print(f"[adapt] wrote {args.out}")
  return 0 if worst < 1e-5 else 1


if __name__ == "__main__":
  sys.exit(main())
