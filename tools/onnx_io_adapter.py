"""Wrap a trained policy ONNX in the organizer's input/output layout.

The trained network expects OUR observation layout (robots/obs_spec.py
training layout) and returns actions in OUR joint order and convention. This
tool adds, inside the same single ONNX file:

  kit obs --Gather(obs_perm)--Mul(obs_mul)--Add(obs_add)--> trained net
          --Gather(act_perm)--Mul(act_mul)--Add(act_add)--> kit actions

and renames the input/output tensors to the kit's names. Steps that are an
identity are left out. No weights change. The tool then checks, on random
kit inputs, that the wrapped model equals "numpy adapter + original model"
(max |diff| ~1e-6) and writes ONE self-contained file.

  # export-only path (kit term set == our default layout, existing checkpoint):
  .venv-tools/bin/python tools/onnx_io_adapter.py \
      --onnx runs/x/export/policy.onnx --spec robots/kits/my_kit.yaml \
      --robot g1_23 --out deliver/policy.onnx
  .venv-tools/bin/python tools/validate_onnx.py --onnx deliver/policy.onnx \
      --spec robots/kits/my_kit.yaml

pipeline/export_policy.py --kit_spec calls adapt() directly after training.
Requires numpy, onnx, onnxruntime, pyyaml.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from robots import obs_spec  # pylint: disable=wrong-import-position


def _is_identity(perm, mul, add, n_in) -> tuple[bool, bool, bool]:
  return (len(perm) == n_in and np.array_equal(perm, np.arange(len(perm))),
          bool(np.allclose(mul, 1.0)), bool(np.allclose(add, 0.0)))


def adapt(model: onnx.ModelProto, plan: obs_spec.Plan) -> onnx.ModelProto:
  """Returns `model` rewired to the plan's kit layout (modifies in place)."""
  g = model.graph
  if len(g.input) != 1 or len(g.output) != 1:
    raise ValueError("expected a single-input single-output policy graph")
  width = g.input[0].type.tensor_type.shape.dim[1].dim_value
  if width and width != plan.train_dim:
    raise ValueError(
        f"policy input width {width} != training layout {plan.train_dim}"
        f" ({plan.train_terms}). Was it trained with this KIT_SPEC (or, for the"
        " export-only path, with our default layout)?")
  nj_out = g.output[0].type.tensor_type.shape.dim[1].dim_value
  if nj_out and nj_out != len(plan.act_perm):
    raise ValueError(f"policy output width {nj_out} != {len(plan.act_perm)}")

  in_name, out_name = g.input[0].name, g.output[0].name
  kit_in, kit_out = plan.onnx_input["name"], plan.onnx_output["name"]
  inner_in, inner_out = "__train_obs", "__train_actions"
  # rename the trained graph's boundary tensors to private names
  for node in g.node:
    node.input[:] = [inner_in if x == in_name else x for x in node.input]
    node.output[:] = [inner_out if x == out_name else x for x in node.output]

  pre, post, inits = [], [], []

  def chain(nodes, src, dst, perm, mul, add, n_in, tag):
    """src -> [Gather] -> [Mul] -> [Add] -> dst, skipping identities."""
    same_perm, unit_mul, zero_add = _is_identity(perm, mul, add, n_in)
    steps = []
    if not same_perm:
      inits.append(numpy_helper.from_array(np.asarray(perm, np.int64), f"{tag}_perm"))
      steps.append(("Gather", f"{tag}_perm", {"axis": 1}))
    if not unit_mul:
      inits.append(numpy_helper.from_array(np.asarray(mul, np.float32)[None], f"{tag}_mul"))
      steps.append(("Mul", f"{tag}_mul", {}))
    if not zero_add:
      inits.append(numpy_helper.from_array(np.asarray(add, np.float32)[None], f"{tag}_add"))
      steps.append(("Add", f"{tag}_add", {}))
    if not steps:
      steps.append(("Identity", None, {}))
    cur = src
    for i, (op, init, attrs) in enumerate(steps):
      out = dst if i == len(steps) - 1 else f"{tag}_{i}"
      ins = [cur] + ([init] if init else [])
      nodes.append(helper.make_node(op, ins, [out], name=f"{tag}_{op.lower()}", **attrs))
      cur = out

  chain(pre, kit_in, inner_in, plan.obs_perm, plan.obs_mul, plan.obs_add,
        plan.kit_dim, "kit_obs")
  chain(post, inner_out, kit_out, plan.act_perm, plan.act_mul, plan.act_add,
        len(plan.act_perm), "kit_act")

  g.initializer.extend(inits)
  nodes = pre + list(g.node) + post
  del g.node[:]
  g.node.extend(nodes)

  # graph signature = kit's (name + shape; dynamic dims kept as dim_param)
  def set_sig(vi, name, shape):
    vi.name = name
    dims = vi.type.tensor_type.shape.dim
    del dims[:]
    for d in shape:
      dd = dims.add()
      if isinstance(d, int):
        dd.dim_value = d
      else:
        dd.dim_param = str(d) if d is not None else "batch"
  set_sig(g.input[0], kit_in, plan.onnx_input["shape"])
  set_sig(g.output[0], kit_out, plan.onnx_output["shape"])
  del g.value_info[:]
  model.doc_string = (f"{model.doc_string} | kit I/O adapter from"
                      f" {os.path.basename(plan.spec_path)} (tools/onnx_io_adapter.py)")
  # Machine-readable mark: tools that build OUR observation layout
  # (safety_check, sim2sim) read it and refuse this file instead of feeding a
  # same-width but reordered/rescaled input (a meaningless verdict).
  set_layout_meta(model, LAYOUT_KIT, os.path.basename(plan.spec_path))
  return model


LAYOUT_KEY = "bearhuss.obs_layout"     # "kit" = organizer layout, not ours
LAYOUT_KIT = "kit"
DOC_MARK = "kit I/O adapter from"      # older adapter files: doc_string only


def set_layout_meta(model: onnx.ModelProto, layout: str, spec: str) -> None:
  props = {p.key: p.value for p in model.metadata_props}
  props.update({LAYOUT_KEY: layout, LAYOUT_KEY + ".spec": spec})
  helper.set_model_props(model, props)   # replaces the list with `props`


def equivalence(original: onnx.ModelProto, adapted: onnx.ModelProto,
                plan: obs_spec.Plan, n: int = 64, seed: int = 0) -> float:
  """max |adapted(x_kit) - apply_act(original(apply_obs(x_kit)))|."""
  import onnxruntime as ort  # pylint: disable=g-import-not-at-top
  s_o = ort.InferenceSession(original.SerializeToString(), providers=["CPUExecutionProvider"])
  s_a = ort.InferenceSession(adapted.SerializeToString(), providers=["CPUExecutionProvider"])
  rng = np.random.default_rng(seed)
  worst = 0.0
  dyn = not isinstance(plan.onnx_input["shape"][0], int)
  for i in range(n):
    # dynamic batch kits: also prove batch > 1 works (the trained net is batch 1 inside)
    b = 4 if dyn and i % 2 else 1
    x = rng.normal(size=(b, plan.kit_dim)).astype(np.float32)
    x_tr = plan.apply_obs(x.astype(np.float64)).astype(np.float32)
    a_tr = np.concatenate([s_o.run(None, {original.graph.input[0].name: x_tr[r:r + 1]})[0]
                           for r in range(b)])     # the original is fixed batch 1
    want = plan.apply_act(a_tr.astype(np.float64))
    got = s_a.run(None, {plan.onnx_input["name"]: x})[0]
    worst = max(worst, float(np.abs(got - want).max() / max(1.0, np.abs(want).max())))
  return worst


def _to_kit_opset(model: onnx.ModelProto, plan: obs_spec.Plan) -> onnx.ModelProto:
  """Down-convert to the kit's `onnx.opset` if ours is newer (torch exports 18).

  Our graphs are Gemm/Elu/Mul/Add/Sub/Div/Gather: identical semantics back to
  opset 13, so onnx's version converter is exact here; equivalence() below
  re-checks the numbers on the converted file anyway.
  """
  if not os.path.isfile(plan.spec_path):  # plan built from a dict: no kit file
    return model
  import yaml  # pylint: disable=g-import-not-at-top
  with open(plan.spec_path) as f:
    want = ((yaml.safe_load(f) or {}).get("onnx") or {}).get("opset")
  have = max((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), default=0)
  if not want or have <= int(want):
    return model
  from onnx import version_converter  # pylint: disable=g-import-not-at-top
  conv = version_converter.convert_version(model, int(want))
  onnx.checker.check_model(conv, full_check=True)
  print(f"[adapter] opset {have} -> {want} (kit onnx.opset)")
  return conv


def adapt_file(onnx_in: str, plan: obs_spec.Plan, onnx_out: str) -> float:
  """Load -> adapt -> check -> save as ONE file. Returns the equivalence error."""
  original = onnx.load(onnx_in)            # pulls in external data if any
  adapted = adapt(onnx.load(onnx_in), plan)
  onnx.checker.check_model(adapted)
  adapted = _to_kit_opset(adapted, plan)
  err = equivalence(original, adapted, plan)
  os.makedirs(os.path.dirname(os.path.abspath(onnx_out)) or ".", exist_ok=True)
  onnx.save_model(adapted, onnx_out, save_as_external_data=False)
  return err


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--onnx", required=True, help="trained policy in OUR layout")
  p.add_argument("--spec", required=True, help="kit YAML")
  p.add_argument("--robot", default=None)
  p.add_argument("--out", required=True)
  args = p.parse_args(argv)
  try:
    plan = obs_spec.load_plan(args.spec, args.robot)
  except obs_spec.SpecError as e:
    print(f"error: {e}", file=sys.stderr)
    return 2
  print(plan.summary())
  if os.path.abspath(args.onnx) == os.path.abspath(args.out):
    print("error: --out must differ from --onnx", file=sys.stderr)
    return 2
  try:
    err = adapt_file(args.onnx, plan, args.out)
  except ValueError as e:
    print(f"error: {e}", file=sys.stderr)
    return 2
  print(f"[adapter] wrote {args.out}; max rel |diff| vs numpy reference = {err:.2e}")
  return 0 if err < 1e-5 else 1


if __name__ == "__main__":
  sys.exit(main())
