"""Export a checkpoint for deployment + write the sim-to-real contract.

Outputs in --out_dir:
  policy.pt          TorchScript actor (obs normalizer baked in, deterministic)
  policy.onnx        same, ONNX (only if the `onnx` package is importable)
  deploy_spec.json   everything a real-robot loop must match EXACTLY:
                     control rate, joint order, PD gains, action scale/offset,
                     observation layout. Read from the Playground's own
                     constants, never typed by hand.

With --kit_spec (or $KIT_SPEC) = the organizer's obs spec (robots/kits/):
  the env is built from that spec's training layout (OBS_SPEC, written here
  as obs_spec_train.json unless already set), the trained net is saved as
  policy_train_layout.onnx, and obs_plan.json holds the adapter. The kit
  deliverable is made by tools/onnx_io_adapter.py (new_clip.sh runs it with
  the tools venv, which has onnxruntime for the equivalence check).

Then a parity check: the exported TorchScript and the training-time policy
must give the same actions on real observations from the env (max |diff|
printed). If that number is not ~1e-6, do NOT put that file on a robot.

Example:
  ~/mujoco_playground/.venv/bin/python pipeline/export_policy.py \
      --motion=runs/dance2/ref.npz --checkpoint=runs/dance2/model_499.pt \
      --out_dir=runs/dance2/export
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import _sim  # pylint: disable=g-import-not-at-top,wrong-import-position
from robots import obs_spec  # pylint: disable=g-import-not-at-top,wrong-import-position
from robots import robot_config  # pylint: disable=g-import-not-at-top,wrong-import-position


def actor_obs_layout(robot: robot_config.RobotConfig,
                     has_state_estimation: bool) -> list[tuple[str, int]]:
  """Actor obs terms in concatenation order, from robots/<name>.yaml.

  The script checks that the sum matches the real observation width, so a
  silent change upstream fails loudly here instead of on the robot.
  """
  return robot.actor_obs_layout(has_state_estimation, labels=True)


def deploy_spec(robot: robot_config.RobotConfig, control_dt: float,
                obs_width: int, has_state_estimation: bool) -> dict:
  """Builds the deploy contract from the robot config.

  The config is cross-checked against the Playground constants the env was
  built from (check_against_playground); a mismatch is reported in the spec
  and makes main() fail, so the file can never disagree with the simulator.
  """
  try:
    pg_mismatch = robot_config.check_against_playground(robot)
  except ImportError as e:
    pg_mismatch = [f"could not import Playground to cross-check: {e}"]

  layout = actor_obs_layout(robot, has_state_estimation)
  expected = sum(n for _, n in layout)
  return {
      "robot": robot.name,
      "robot_config": os.path.relpath(robot.path, os.path.dirname(robot_config.ROBOTS_DIR)),
      "config_vs_playground_mismatches": pg_mismatch,
      "control_dt_s": control_dt,
      "control_hz": round(1.0 / control_dt, 3),
      "joint_names": robot.joint_names,
      # q_target = default_joint_pos + action_scale * action, then PD:
      # tau = kp * (q_target - q) - kd * qdot, clipped to effort_limit.
      "default_joint_pos": robot.default_joint_pos,
      "action_scale": robot.action_scale,
      "kp": robot.kp,
      "kd": robot.kd,
      "effort_limit": robot.effort_limit,
      "obs_width_actual": obs_width,
      "obs_width_expected": expected,
      "obs_layout": [{"term": t, "size": n} for t, n in layout],
      "has_state_estimation": has_state_estimation,
      "notes": (
          "obs is normalized INSIDE policy.pt/onnx; feed raw values. "
          "motion_anchor_pos_b and base_lin_vel need a state estimator on a "
          "real robot; retrain with has_state_estimation=False if you have none."
      ),
  }


# ---------------------------------------------------------------------------
# Policy contract (pipeline/dr.py CONTRACT): low-pass and/or target clamp the
# policy was trained with, baked into the exported files so a plain
# "obs -> actions" loop that feeds the output back as last action is exact.
# ---------------------------------------------------------------------------


def last_action_slice(terms: list[tuple[str, int, int]]) -> tuple[int, int]:
  """[start, end) of the NEWEST last-action frame in the flat actor obs.

  terms: (name, size per frame, history) in concatenation order; a term with
  history H is stored oldest..newest (reaf), so the newest frame is the last
  `size` values of its block. The last action is NOT always the final term:
  an organizer spec (robots/obs_spec.py) appends its extra terms after it.
  """
  off, found = 0, None
  for name, size, hist in terms:
    block = size * (hist + 1)
    if name in ("last_action", "actions"):
      if found is not None:
        raise ValueError("two last-action terms in the actor layout")
      found = (off + block - size, off + block)
    off += block
  if found is None:
    raise ValueError("the actor layout has no last_action term: a low-pass"
                     " contract cannot be baked (it needs the previous output)")
  return found


def find_run_dr_json(checkpoint: str, levels: int = 3) -> str | None:
  """dr.json that new_clip.sh wrote for the run this checkpoint came from.

  Checkpoints live in <run>/train/[<sub>/]model_N.pt; dr.json in <run>/.
  """
  d = os.path.dirname(os.path.abspath(checkpoint))
  for _ in range(levels):
    p = os.path.join(d, "dr.json")
    if os.path.exists(p):
      return p
    d = os.path.dirname(d)
  return None


def resolve_contract(checkpoint: str, override: str | None = None
                     ) -> tuple[str, str]:
  """(contract spec string, where it came from). Raises ValueError on a clash.

  Order: --contract override, else $DR_CONTRACT (new_clip.sh always sets it),
  else the run's dr.json. When both $DR_CONTRACT and dr.json exist they must
  agree, and the trained low-pass alpha must equal dr.RANGES.lpf_alpha.
  """
  import dr  # pipeline/dr.py  # pylint: disable=g-import-not-at-top
  path = find_run_dr_json(checkpoint)
  trained, alpha = None, None
  if path:
    with open(path, encoding="utf-8") as f:
      d = json.load(f)
    trained = dr.contract_of(dr.parse_spec(",".join(d.get("components", []))))
    alpha = d.get("lpf_alpha")
  if override is not None:
    comps = dr.contract_of(dr.parse_spec(override))
    if trained is not None and comps != trained:
      print(f"[export] WARNING: --contract {override!r} overrides {path}"
            f" ({','.join(trained) or 'none'})", file=sys.stderr)
    return ",".join(comps), "--contract"
  env = os.environ.get("DR_CONTRACT")
  if env is not None:
    comps = dr.contract_of(dr.parse_spec(env))
    if trained is not None and comps != trained:
      raise ValueError(
          f"DR_CONTRACT={env!r} but {path} says the checkpoint was trained with"
          f" {','.join(trained) or 'no contract'}. Unset DR_CONTRACT (the run's"
          " dr.json is used) or pass --contract on purpose.")
    src = "$DR_CONTRACT"
  elif trained is not None:
    comps, src = trained, path
  else:
    print(f"[export] no dr.json next to {checkpoint}: assuming NO lpf/cliptargets"
          " contract. If it was trained with DR=...lpf, pass --contract=lpf.",
          file=sys.stderr)
    comps, src = (), "default (no dr.json)"
  if "lpf" in comps and alpha is not None and abs(alpha - dr.RANGES.lpf_alpha) > 1e-9:
    raise ValueError(f"{path}: trained with lpf_alpha={alpha}, pipeline/dr.py now"
                     f" has {dr.RANGES.lpf_alpha}; the baked filter would differ")
  return ",".join(comps), src


def contract_params(nj: int, la: tuple[int, int] | None = None) -> dict | None:
  """alpha / action bounds from $DR_CONTRACT, or None if there is none.

  la: last_action_slice() of the actor layout (default: the last nj values).
  """
  import dr  # pipeline/dr.py  # pylint: disable=g-import-not-at-top
  comps = dr.parse_spec(os.environ.get("DR_CONTRACT", ""))
  if not comps:
    return None
  alpha = dr.RANGES.lpf_alpha if "lpf" in comps else 1.0
  lo, hi = dr.action_bounds() if "cliptargets" in comps else ([-1e9] * nj, [1e9] * nj)
  start, end = la if la is not None else (-nj, None)
  if end is not None and end - start != nj:
    raise ValueError(f"last_action slice {la} is not {nj} wide")
  return {"components": list(comps), "alpha": alpha, "action_lo": lo,
          "action_hi": hi, "nj": nj, "last_action_start": start,
          "last_action_end": end}


def apply_contract_torch(a, obs, c):
  """Reference implementation (used for the parity check)."""
  import torch  # pylint: disable=g-import-not-at-top
  prev = obs[..., c["last_action_start"]:c["last_action_end"]]
  y = c["alpha"] * a + (1.0 - c["alpha"]) * prev
  lo = torch.as_tensor(c["action_lo"], dtype=y.dtype, device=y.device)
  hi = torch.as_tensor(c["action_hi"], dtype=y.dtype, device=y.device)
  return torch.maximum(torch.minimum(y, hi), lo)


def bake_contract_jit(path: str, c: dict) -> None:
  import torch  # pylint: disable=g-import-not-at-top

  class Wrapped(torch.nn.Module):

    def __init__(self, net, alpha: float, lo, hi, start: int, end: int):
      super().__init__()
      self.net = net
      self.alpha = alpha
      self.start = start
      self.end = end
      self.register_buffer("lo", torch.tensor(lo, dtype=torch.float32))
      self.register_buffer("hi", torch.tensor(hi, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
      a = self.net(obs)
      y = self.alpha * a + (1.0 - self.alpha) * obs[..., self.start:self.end]
      return torch.maximum(torch.minimum(y, self.hi), self.lo)

  end = c["last_action_end"]
  # TorchScript wants ints: end None ("to the end", start = -nj) -> a huge end.
  w = Wrapped(torch.jit.load(path), c["alpha"], c["action_lo"], c["action_hi"],
              int(c["last_action_start"]), 2**62 if end is None else int(end))
  torch.jit.save(torch.jit.script(w), path)


def bake_contract_onnx(path: str, c: dict) -> None:
  """Appends Slice/Mul/Add/Min/Max after the network inside policy.onnx."""
  import numpy as np  # pylint: disable=g-import-not-at-top
  import onnx  # pylint: disable=g-import-not-at-top
  from onnx import helper, numpy_helper  # pylint: disable=g-import-not-at-top
  m = onnx.load(path)
  g = m.graph
  in_name, out_name = g.input[0].name, g.output[0].name
  raw = out_name + "_net"
  for node in g.node:  # the network's last node now writes `raw`
    node.output[:] = [raw if o == out_name else o for o in node.output]
  f32 = lambda x: np.asarray(x, dtype=np.float32)  # pylint: disable=unnecessary-lambda-assignment
  g.initializer.extend([
      numpy_helper.from_array(np.array([c["last_action_start"]], np.int64), "dr_start"),
      numpy_helper.from_array(np.array([np.iinfo(np.int64).max
                                        if c["last_action_end"] is None
                                        else c["last_action_end"]], np.int64), "dr_end"),
      numpy_helper.from_array(np.array([1], np.int64), "dr_axes"),
      numpy_helper.from_array(f32(c["alpha"]), "dr_alpha"),
      numpy_helper.from_array(f32(1.0 - c["alpha"]), "dr_beta"),
      numpy_helper.from_array(f32([c["action_lo"]]), "dr_lo"),
      numpy_helper.from_array(f32([c["action_hi"]]), "dr_hi"),
  ])
  g.node.extend([
      helper.make_node("Slice", [in_name, "dr_start", "dr_end", "dr_axes"], ["dr_prev"]),
      helper.make_node("Mul", [raw, "dr_alpha"], ["dr_a"]),
      helper.make_node("Mul", ["dr_prev", "dr_beta"], ["dr_b"]),
      helper.make_node("Add", ["dr_a", "dr_b"], ["dr_y"]),
      helper.make_node("Min", ["dr_y", "dr_hi"], ["dr_yc"]),
      helper.make_node("Max", ["dr_yc", "dr_lo"], [out_name]),
  ])
  onnx.checker.check_model(m)
  onnx.save_model(m, path, save_as_external_data=False)


def main() -> int:
  p = argparse.ArgumentParser(description="Export policy + deploy contract.")
  p.add_argument("--motion", required=True)
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--out_dir", required=True)
  p.add_argument("--device", default="cpu")
  p.add_argument("--robot", default=None,
                 help="robots/<name>.yaml name or path (default $ROBOT or g1_29)")
  p.add_argument("--kit_spec", default=os.environ.get("KIT_SPEC") or None,
                 help="organizer obs spec YAML (robots/kits/); default $KIT_SPEC")
  p.add_argument("--no_state_estimation", action="store_true",
                 help="Set if the checkpoint was trained with"
                      " has_state_estimation=False.")
  p.add_argument("--contract", default=None,
                 help="policy contract to bake (lpf / cliptargets / none)."
                      " Default: $DR_CONTRACT, else the checkpoint run's dr.json."
                      " Only to override a wrong dr.json on purpose.")
  args = p.parse_args()

  import torch  # pylint: disable=g-import-not-at-top

  # NOTE: _sim.load builds the env with the task defaults. A checkpoint trained
  # with has_state_estimation=False has a narrower input and will fail to load
  # here; that error is the correct outcome until the env is built to match.
  robot = robot_config.load(args.robot)
  robot_config.apply_playground_env(robot)  # error if it disagrees with $ROBOT
  os.makedirs(args.out_dir, exist_ok=True)
  global _OUT_DIR  # pylint: disable=global-statement
  _OUT_DIR = args.out_dir
  marker = os.path.join(args.out_dir, FAILED_MARKER)
  if os.path.exists(marker):
    os.remove(marker)   # a re-export into the same folder starts clean

  # --- 0a) Policy contract (lpf / cliptargets) of THIS checkpoint. It must be
  #     known before the env is built (benchmark._build_env reads
  #     $DR_CONTRACT). A hand-run export of an lpf-trained checkpoint without
  #     DR_CONTRACT used to drop the filter silently: parity still passed
  #     (both sides unfiltered) but the robot fed back raw actions as the
  #     "last action" the policy was trained to see filtered.
  try:
    spec_c, src_c = resolve_contract(args.checkpoint, args.contract)
  except ValueError as e:
    print(f"[export] {e}", file=sys.stderr)
    return 2
  os.environ["DR_CONTRACT"] = spec_c
  print(f"[export] policy contract: {spec_c or 'none'} ({src_c})")

  # --- 0) Organizer obs spec: build the env in its training layout. ---
  plan = None
  if args.kit_spec:
    if args.no_state_estimation:
      print("[export] --kit_spec decides the obs; drop --no_state_estimation",
            file=sys.stderr)
      return 2
    plan = obs_spec.load_plan(args.kit_spec, robot.name)
    train_json = plan.train_json(robot.nj)
    with open(os.path.join(args.out_dir, "obs_plan.json"), "w") as f:
      json.dump({"train": train_json, "adapter": plan.adapter_json()}, f)
    if os.environ.get("OBS_SPEC"):
      with open(os.environ["OBS_SPEC"]) as f:
        cur = json.load(f)
      key = lambda d: [(t["name"], t["history"]) for t in d["actor_terms"]]
      if key(cur) != key(train_json):
        print(f"[export] OBS_SPEC={os.environ['OBS_SPEC']} disagrees with"
              f" {args.kit_spec}: {key(cur)} vs {key(train_json)}", file=sys.stderr)
        return 2
    else:
      path = os.path.join(os.path.abspath(args.out_dir), "obs_spec_train.json")
      with open(path, "w") as f:
        json.dump(train_json, f, indent=1)
      os.environ["OBS_SPEC"] = path   # read by the Playground task at env build
    print(plan.summary())
  loaded = _sim.load(args.motion, args.checkpoint, args.device,
                     env_id=robot.env_id)

  # --- 1) Exports (rsl_rl's own exporters: normalizer is included). ---
  loaded.runner.export_policy_to_jit(args.out_dir, "policy.pt")
  onnx_ok = True
  try:
    loaded.runner.export_policy_to_onnx(args.out_dir, "policy.onnx")
  except Exception as e:  # pylint: disable=broad-except
    onnx_ok = False
    print(f"[export] ONNX skipped: {e}", file=sys.stderr)
  if onnx_ok:
    # The competition deliverable is ONE .onnx file, but torch.onnx may write
    # the weights to policy.onnx.data next to it (it did on 2026-12-10).
    # Embed them so the .onnx can be copied alone. Weights are unchanged.
    onnx_path = os.path.join(args.out_dir, "policy.onnx")
    try:
      import onnx  # pylint: disable=g-import-not-at-top
      model = onnx.load(onnx_path, load_external_data=True)
      onnx.save_model(model, onnx_path, save_as_external_data=False)
      for f in os.listdir(args.out_dir):
        if f.startswith("policy.onnx") and f != "policy.onnx":
          os.remove(os.path.join(args.out_dir, f))
      onnx.checker.check_model(onnx_path)
      if plan is not None:
        # keep the training-layout net under its own name; the kit file is
        # made from it by tools/onnx_io_adapter.py
        os.replace(onnx_path, os.path.join(args.out_dir, "policy_train_layout.onnx"))
    except Exception as e:  # pylint: disable=broad-except
      onnx_ok = False
      print(f"[export] could not embed ONNX weights ({e}); the export is NOT"
            " a single file. Check with tools/validate_onnx.py",
            file=sys.stderr)

  # --- 2) Parity: exported TorchScript vs training-time policy on real obs. ---
  # Where the last action sits in the actor obs: from the kit's training
  # layout when there is one (its extra terms come AFTER last_action), else
  # from robots/<name>.yaml.
  if plan is not None:
    la_terms = [(n, obs_spec.term_size(n, robot.nj), h) for n, h in plan.train_terms]
  else:
    la_terms = [(n, s, 0) for n, s in
                robot.actor_obs_layout(not args.no_state_estimation)]
  contract = (contract_params(robot.nj, last_action_slice(la_terms))
              if os.environ.get("DR_CONTRACT") else None)
  if contract:
    # With --kit_spec the ONNX was renamed above; bake into the file that is
    # there (the adapter then wraps the baked net).
    onnx_file = "policy_train_layout.onnx" if plan is not None else "policy.onnx"
    bake_contract_jit(os.path.join(args.out_dir, "policy.pt"), contract)
    if onnx_ok:
      bake_contract_onnx(os.path.join(args.out_dir, onnx_file), contract)
    print(f"[export] baked policy contract {contract['components']}"
          f" (alpha={contract['alpha']}, last_action obs"
          f" [{contract['last_action_start']}:{contract['last_action_end']}])"
          f" into policy.pt{' and ' + onnx_file if onnx_ok else ''}")

  jit = torch.jit.load(os.path.join(args.out_dir, "policy.pt"))
  obs, _ = loaded.vec.reset()
  max_diff = 0.0
  # Independent check of the slice: what the env applied at step t must show
  # up as the last-action obs at t+1 (play mode: no obs noise). Catches a
  # wrong offset, which the parity above cannot (both sides use the slice).
  feedback_diff, prev_want = 0.0, None
  for _ in range(50):  # 1 s of real observations
    with torch.no_grad():
      a_ref = loaded.policy(obs)
      flat = obs["policy"].detach().to("cpu", torch.float32)
      if contract and prev_want is not None:
        seen = flat[..., contract["last_action_start"]:contract["last_action_end"]]
        feedback_diff = max(feedback_diff, float((seen - prev_want).abs().max()))
      a_jit = jit(flat)
      # With a contract the file outputs the filtered/clamped action, which
      # is what the env applies (and shows as next "last action").
      want = (apply_contract_torch(a_ref.cpu(), flat, contract) if contract
              else a_ref.cpu())
      max_diff = max(max_diff, float((want - a_jit).abs().max()))
      prev_want = want
      obs, _, dones, _ = loaded.vec.step(a_ref)
      if bool(torch.as_tensor(dones).any()):
        prev_want = None   # reset zeroes the filter: nothing to compare

  # --- 3) Contract file. ---
  spec = deploy_spec(robot, loaded.control_dt, int(flat.shape[-1]),
                     not args.no_state_estimation)
  if plan is not None:
    spec["obs_width_expected"] = plan.train_dim
    spec["obs_layout"] = [{"term": n + (f" (history {h})" if h else ""),
                           "size": obs_spec.term_size(n, robot.nj) * (h + 1)}
                          for n, h in plan.train_terms]
    spec["has_state_estimation"] = None
    spec["kit_spec"] = os.path.abspath(args.kit_spec)
    spec["kit_obs_layout"] = [{"term": t.kit_name, "ours": t.ours, "dim": t.dim,
                               "history": t.history} for t in plan.kit_terms]
    spec["kit_obs_dim"] = plan.kit_dim
    spec["kit_deliverable"] = plan.file_name
    spec["notes"] = ("policy_train_layout.onnx takes OUR training layout; the"
                     f" deliverable {plan.file_name} (tools/onnx_io_adapter.py)"
                     " takes the kit's layout. " + spec["notes"])
  spec["parity_max_abs_diff"] = max_diff
  spec["onnx_exported"] = onnx_ok
  spec["checkpoint"] = os.path.abspath(args.checkpoint)
  if contract:
    spec["policy_contract"] = {
        **contract,
        "feedback_max_abs_diff": feedback_diff,
        "note": ("Baked into policy.pt/onnx: output = clamp(alpha*net(obs) +"
                 " (1-alpha)*obs[last_action], lo, hi). Feed the output back"
                 " as last_action unchanged; apply q = default + scale*action."),
    }
  with open(os.path.join(args.out_dir, "deploy_spec.json"), "w") as f:
    json.dump(spec, f, indent=2)

  print(f"[export] obs width {spec['obs_width_actual']} (expected"
        f" {spec['obs_width_expected']}), {spec['control_hz']} Hz,"
        f" parity max|diff| = {max_diff:.2e}")
  if spec["obs_width_actual"] != spec["obs_width_expected"]:
    print("[export] OBS LAYOUT MISMATCH: task.py changed; fix actor_obs_layout"
          " before trusting deploy_spec.json", file=sys.stderr)
    return 3
  if spec["config_vs_playground_mismatches"]:
    print("[export] robot config disagrees with the Playground:"
          f" {spec['config_vs_playground_mismatches']}", file=sys.stderr)
    return 5
  if contract and feedback_diff > 1e-4:
    print(f"[export] POLICY CONTRACT SLICE WRONG: the action the env applied"
          f" differs from obs[{contract['last_action_start']}:"
          f"{contract['last_action_end']}] next step by {feedback_diff:.2e}",
          file=sys.stderr)
    return 6
  return 0 if max_diff < 1e-4 else 4


FAILED_MARKER = "EXPORT_FAILED.txt"
_OUT_DIR = None


def _main_with_marker() -> int:
  """main(); on a non-zero exit leaves EXPORT_FAILED.txt in --out_dir.

  tools/safety_check.py refuses an ONNX next to that file: after a failed
  parity / config / contract check the files are still there and look fine.
  """
  rc = main()
  if rc and _OUT_DIR:
    with open(os.path.join(_OUT_DIR, FAILED_MARKER), "w", encoding="utf-8") as f:
      f.write(f"pipeline/export_policy.py exited {rc}. Do NOT ship anything from"
              " this folder; see the export log.\n")
  return rc


if __name__ == "__main__":
  sys.exit(_main_with_marker())
