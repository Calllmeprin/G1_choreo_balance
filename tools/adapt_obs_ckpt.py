"""Warm start across observation layouts: rewrite a checkpoint's actor input layer.

Columns are matched by quantity (term, frame age, element). Matched columns keep
their first-layer weights, normalizer statistics and Adam moments. New columns
get zero weights and neutral statistics (mean 0, std 1), so they cannot change
the output until training uses them. All later layers and the critic are kept
(the critic's observations do not depend on the actor layout). Source columns
missing from the target are dropped: the output then differs, and the policy
needs fine-tuning.

usage:
  adapt_obs_ckpt.py --ckpt model_N.pt --src LAYOUT --dst LAYOUT --out new.pt
LAYOUT is `default` (our 130-input layout), a run's obs_spec_train.json, or a
KIT_SPEC .yaml. Then:  KIT_SPEC=... new_clip.sh clip.csv ITERS new.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robots import obs_spec  # noqa: E402

NJ = 23


def terms(layout: str) -> list[tuple[str, int]]:
  """LAYOUT -> [(term, history)] in training order."""
  if layout == "default":
    prof = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "robots/profiles/g1_23.yaml"))
    return [(t[0], 0) for t in prof["observations"]["with_state_estimation"]]
  if layout.endswith((".yaml", ".yml")):
    spec = obs_spec.load_plan(layout, "g1_23").train_json(NJ)
  else:
    spec = json.load(open(layout))
  return [(t["name"], int(t.get("history") or 0)) for t in spec["actor_terms"]]


def columns(layout: list[tuple[str, int]]) -> list[tuple[str, int, int]]:
  """One (quantity, age, element) per input column. History is [t-H, ..., t] per term."""
  out = []
  for name, hist in layout:
    # `command` is ref joint_pos followed by ref joint_vel
    parts = ["ref_joint_pos", "ref_joint_vel"] if name == "command" else [name]
    for age in range(hist, -1, -1):
      for part in parts:
        n = NJ if name == "command" else obs_spec.term_size(part, NJ)
        out += [(part, age, i) for i in range(n)]
  return out


def adapt(ckpt: dict, src: list, dst: list) -> tuple[dict, list]:
  a, b = columns(src), columns(dst)
  where = {c: i for i, c in enumerate(a)}
  keep = [(j, where[c]) for j, c in enumerate(b) if c in where]
  dj, si = [j for j, _ in keep], [i for _, i in keep]
  out = copy.deepcopy(ckpt)
  actor = out["actor_state_dict"]
  if actor["mlp.0.weight"].shape[1] != len(a):
    raise SystemExit(f"checkpoint takes {actor['mlp.0.weight'].shape[1]} inputs, --src layout has {len(a)}")

  def remap(t: torch.Tensor, fill: float) -> torch.Tensor:
    new = t.new_full((t.shape[0], len(b)), fill)
    new[:, dj] = t[:, si]
    return new

  first = ckpt["actor_state_dict"]["mlp.0.weight"]
  actor["mlp.0.weight"] = remap(first, 0.0)
  for key, fill in (("mean", 0.0), ("var", 1.0), ("std", 1.0)):
    k = f"obs_normalizer._{key}"
    actor[k] = remap(actor[k], fill)
  for state in out["optimizer_state_dict"]["state"].values():
    if state["exp_avg"].shape == first.shape:
      state["exp_avg"] = remap(state["exp_avg"], 0.0)
      state["exp_avg_sq"] = remap(state["exp_avg_sq"], 0.0)
  dropped = sorted({c[0] for c in a if c not in set(b)})
  return out, [len(keep), len(b) - len(keep), dropped]


def act(actor: dict, x: torch.Tensor) -> torch.Tensor:
  """The actor's mean action (same maths as rsl_rl MLPModel with ELU)."""
  h = (x - actor["obs_normalizer._mean"]) / (actor["obs_normalizer._std"] + 1e-2)
  for i in (0, 2, 4, 6):
    h = h @ actor[f"mlp.{i}.weight"].T + actor[f"mlp.{i}.bias"]
    if i < 6:
      h = torch.nn.functional.elu(h)
  return h


def self_check(ckpt: dict, src: list, out: dict, dst: list) -> None:
  """Outputs match when new inputs are arbitrary and dropped ones sit at their mean."""
  a, b = columns(src), columns(dst)
  where = {c: j for j, c in enumerate(b)}
  g = torch.Generator().manual_seed(0)
  mean = ckpt["actor_state_dict"]["obs_normalizer._mean"]
  x = mean + torch.randn(8, len(a), generator=g)
  y = torch.randn(8, len(b), generator=g)
  for i, c in enumerate(a):
    if c in where:
      y[:, where[c]] = x[:, i]
    else:
      x[:, i] = mean[0, i]
  err = (act(ckpt["actor_state_dict"], x) - act(out["actor_state_dict"], y)).abs().max().item()
  assert err < 1e-4, f"output changed by {err}"
  print(f"self-check: matched inputs give the same action (max diff {err:.1e})")


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  for f in ("ckpt", "src", "dst", "out"):
    p.add_argument(f"--{f}", required=True)
  args = p.parse_args()
  if Path(args.out).exists():
    raise SystemExit(f"{args.out} exists; choose a new name")
  ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
  src, dst = terms(args.src), terms(args.dst)
  out, (kept, new, dropped) = adapt(ckpt, src, dst)
  self_check(ckpt, src, out, dst)
  print(f"columns: {kept} carried over, {new} new (zero weight), dropped terms: {dropped or 'none'}")
  torch.save(out, args.out)
  print("wrote", args.out)


if __name__ == "__main__":
  main()
