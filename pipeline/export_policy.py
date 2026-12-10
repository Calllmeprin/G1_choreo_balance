"""Export a checkpoint for deployment + write the sim-to-real contract.

Outputs in --out_dir:
  policy.pt          TorchScript actor (obs normalizer baked in, deterministic)
  policy.onnx        same, ONNX (only if the `onnx` package is importable)
  deploy_spec.json   everything a real-robot loop must match EXACTLY:
                     control rate, joint order, PD gains, action scale/offset,
                     observation layout. Read from the Playground's own
                     constants, never typed by hand.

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
import _sim  # pylint: disable=g-import-not-at-top,wrong-import-position


# Actor observation terms in the order task.py declares them (dict order is
# the concatenation order). Sizes use NJ = 29 joints. The script checks that
# the sum matches the real observation width, so a silent change upstream
# fails loudly here instead of on the robot.
def actor_obs_layout(nj: int, has_state_estimation: bool) -> list[tuple[str, int]]:
  layout = [
      ("command (ref joint_pos + ref joint_vel)", 2 * nj),
      ("motion_anchor_pos_b (ref torso pos in robot torso frame)", 3),
      ("motion_anchor_ori_b (ref torso rot in robot torso frame, 6D)", 6),
      ("base_lin_vel (IMU frame)", 3),
      ("base_ang_vel (IMU gyro)", 3),
      ("joint_pos - default_joint_pos", nj),
      ("joint_vel", nj),
      ("last action", nj),
  ]
  if not has_state_estimation:  # task.py pops these two without an estimator
    layout = [t for t in layout
              if not t[0].startswith(("motion_anchor_pos_b", "base_lin_vel"))]
  return layout


def deploy_spec(control_dt: float, obs_width: int,
                has_state_estimation: bool) -> dict:
  """Reads the actuator/joint constants straight from the Playground."""
  from mujoco_playground.robots.g1.sim import device as g1  # pylint: disable=g-import-not-at-top
  from reaf.simulation.torch import mujoco_types  # pylint: disable=g-import-not-at-top

  # Per-joint PD gains / effort limits from the actuator groups.
  kp, kd, effort = {}, {}, {}
  for grp in g1.G1_ACTUATOR_GROUPS:
    for name in mujoco_types.match_names(grp.target_names_expr, g1.JOINT_NAMES):
      kp[name], kd[name], effort[name] = grp.stiffness, grp.damping, grp.effort_limit

  layout = actor_obs_layout(g1.NUM_JOINTS, has_state_estimation)
  expected = sum(n for _, n in layout)
  return {
      "control_dt_s": control_dt,
      "control_hz": round(1.0 / control_dt, 3),
      "joint_names": list(g1.JOINT_NAMES),
      # q_target = default_joint_pos + action_scale * action, then PD:
      # tau = kp * (q_target - q) - kd * qdot, clipped to effort_limit.
      "default_joint_pos": list(g1.KNEES_BENT_JOINT_POS),
      "action_scale": list(g1.ACTION_SCALE_VECTOR),
      "kp": [kp[n] for n in g1.JOINT_NAMES],
      "kd": [kd[n] for n in g1.JOINT_NAMES],
      "effort_limit": [effort[n] for n in g1.JOINT_NAMES],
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


def main() -> int:
  p = argparse.ArgumentParser(description="Export policy + deploy contract.")
  p.add_argument("--motion", required=True)
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--out_dir", required=True)
  p.add_argument("--device", default="cpu")
  p.add_argument("--no_state_estimation", action="store_true",
                 help="Set if the checkpoint was trained with"
                      " has_state_estimation=False.")
  args = p.parse_args()

  import torch  # pylint: disable=g-import-not-at-top

  # NOTE: _sim.load builds the env with the task defaults. A checkpoint trained
  # with has_state_estimation=False has a narrower input and will fail to load
  # here; that error is the correct outcome until the env is built to match.
  loaded = _sim.load(args.motion, args.checkpoint, args.device)
  os.makedirs(args.out_dir, exist_ok=True)

  # --- 1) Exports (rsl_rl's own exporters: normalizer is included). ---
  loaded.runner.export_policy_to_jit(args.out_dir, "policy.pt")
  onnx_ok = True
  try:
    loaded.runner.export_policy_to_onnx(args.out_dir, "policy.onnx")
    # The organizers require ONE .onnx file. The torch exporter may write the
    # weights to a side file (policy.onnx.data); fold them back into the graph.
    import onnx  # pylint: disable=g-import-not-at-top
    onnx_path = os.path.join(args.out_dir, "policy.onnx")
    model = onnx.load(onnx_path, load_external_data=True)
    onnx.save(model, onnx_path, save_as_external_data=False)
    side = onnx_path + ".data"
    if os.path.exists(side):
      os.remove(side)
    onnx.checker.check_model(onnx_path)
  except Exception as e:  # pylint: disable=broad-except
    onnx_ok = False
    print(f"[export] ONNX skipped: {e}", file=sys.stderr)

  # --- 2) Parity: exported TorchScript vs training-time policy on real obs. ---
  jit = torch.jit.load(os.path.join(args.out_dir, "policy.pt"))
  obs, _ = loaded.vec.reset()
  max_diff = 0.0
  for _ in range(50):  # 1 s of real observations
    with torch.no_grad():
      a_ref = loaded.policy(obs)
      flat = obs["policy"].detach().to("cpu", torch.float32)
      a_jit = jit(flat)
      max_diff = max(max_diff, float((a_ref.cpu() - a_jit).abs().max()))
      obs, _, _, _ = loaded.vec.step(a_ref)

  # --- 3) Contract file. ---
  spec = deploy_spec(loaded.control_dt, int(flat.shape[-1]),
                     not args.no_state_estimation)
  spec["parity_max_abs_diff"] = max_diff
  spec["onnx_exported"] = onnx_ok
  spec["checkpoint"] = os.path.abspath(args.checkpoint)
  with open(os.path.join(args.out_dir, "deploy_spec.json"), "w") as f:
    json.dump(spec, f, indent=2)

  print(f"[export] obs width {spec['obs_width_actual']} (expected"
        f" {spec['obs_width_expected']}), {spec['control_hz']} Hz,"
        f" parity max|diff| = {max_diff:.2e}")
  if spec["obs_width_actual"] != spec["obs_width_expected"]:
    print("[export] OBS LAYOUT MISMATCH: task.py changed; fix actor_obs_layout"
          " before trusting deploy_spec.json", file=sys.stderr)
    return 3
  return 0 if max_diff < 1e-4 else 4


if __name__ == "__main__":
  sys.exit(main())
