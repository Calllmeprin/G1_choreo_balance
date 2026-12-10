"""Write a self-contained robot profile YAML from the model we actually train on.

Everything is read from the compiled MuJoCo model and the Playground device
module (selected by robots/<name>.yaml -> playground_env), not typed by hand,
so the profile matches training exactly. For teammates without this machine.

  PYTHONPATH=~/mujoco_playground-g23 \
  MUJOCO_PLAYGROUND_LOCAL_DIR=~/mujoco_playground/.local CUDA_VISIBLE_DEVICES= \
  ~/mujoco_playground/.venv/bin/python tools/export_robot_profile.py \
      --robot g1_23 --out robots/profiles/g1_23.yaml
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from robots import robot_config  # pylint: disable=wrong-import-position

G1_29_CSV_ORDER = robot_config.load("g1_29").joint_names


def _r(x, n=6):
  return [round(float(v), n) for v in x]


def build(name: str) -> dict:
  cfg = robot_config.load(name)
  robot_config.apply_playground_env(cfg)
  import mujoco  # pylint: disable=g-import-not-at-top
  from mujoco_playground.robots.g1.sim import device, scene  # pylint: disable=g-import-not-at-top
  from mujoco_playground.tasks.whole_body.tracking import task  # pylint: disable=g-import-not-at-top
  from reaf.simulation.torch import mujoco_types  # pylint: disable=g-import-not-at-top

  model = scene.g1_robot_spec().compile()
  joints = list(device.JOINT_NAMES)
  kp, kd, eff, arm = {}, {}, {}, {}
  for g in device.G1_ACTUATOR_GROUPS:
    for n in mujoco_types.match_names(g.target_names_expr, device.JOINT_NAMES):
      kp[n], kd[n], eff[n], arm[n] = g.stiffness, g.damping, g.effort_limit, g.armature
  limits = [_r(model.jnt_range[model.joint(j).id]) for j in joints]
  soft = mujoco_types.soft_joint_limits(model, joints,
                                        device.SOFT_JOINT_POS_LIMIT_FACTOR)
  act_order = [model.joint(model.actuator_trnid[i, 0]).name for i in range(model.nu)]
  pg = subprocess.run(["git", "-C", os.path.dirname(device.__file__), "rev-parse",
                       "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
  dropped = [j for j in G1_29_CSV_ORDER if j not in joints]
  added = [j for j in joints if j not in G1_29_CSV_ORDER]

  mjcf = {
      "uri": device.G1_XML_URI,
      "playground_variant": f"G1_VARIANT={device.G1_VARIANT} (MuJoCo Playground branch ness-g23 @ {pg}; patches/playground/ness-g23/)",
      "built_by": "mujoco_playground/robots/g1/sim/scene.py g1_robot_spec(): collision setup, PD position actuators, init_state keyframe",
  }
  if device.G1_VARIANT == "23":
    mjcf["source"] = "MuJoCo Menagerie unitree_g1/g1_mjlab.xml (29-DoF G1, BSD-3-Clause, Unitree)"
    mjcf["conversion"] = ("joints waist_roll, waist_pitch, left/right wrist_pitch, wrist_yaw deleted; "
                          "their links are welded at 0 rad (as on the real 23-DoF G1)")
  elif device.IS_R1:
    mjcf["source"] = ("unitreerobotics/unitree_mujoco unitree_robots/r1/R1_C++.xml @ "
                      f"{device.R1_MJCF_COMMIT} (official Unitree, BSD-3-Clause)")
    mjcf["conversion"] = ("Unitree's motors/sensors removed; 5 dummy joints (waist_pitch, wrist_pitch/yaw x2; "
                          "range 0, bodies parked at z=20 m) deleted; foot box + 4 spheres named "
                          "{side}_foot1..5_collision; other 13 collision meshes replaced by capsules fitted to "
                          "their bounding boxes; IMU gyro/velocimeter on site 'imu'")
    if device.G1_VARIANT == "r1_26":
      mjcf["conversion"] += ("; head_pitch/head_yaw joints added from unitreerobotics/unitree_ros "
                             "robots/r1_a5_description/r1_a5.urdf (BSD-3), head mass 1.218 kg moved out of torso_link")

  b = model.body
  return {
      "name": cfg.name,
      "description": " ".join(str(cfg.raw.get("description", "")).split()),
      "robot_config": f"robots/{cfg.name}.yaml",
      "mjcf": mjcf,
      "total_mass_kg": round(float(model.body_subtreemass[1]), 3),
      "num_joints": len(joints),
      "joints": joints,
      "joints_note": ("Column order of motion CSV joints, npz joint_pos/joint_vel, policy observations "
                      "(joint terms) and policy actions. All four use this one order."),
      "actuator_order": act_order,
      "actuator_order_note": ("Order of MuJoCo actuators (data.ctrl) inside the sim model only. The policy "
                              "never sees it: actions are mapped to actuators by joint name."),
      "default_pose": {
          "root_pos": _r(device.KNEES_BENT_ROOT_POS, 4),
          "root_quat_wxyz": _r(device.KNEES_BENT_ROOT_QUAT, 4),
          "joint_pos": _r(device.KNEES_BENT_JOINT_POS),
          "note": "bent-knee standing pose = action offset (q_target = default + action_scale * action)",
      },
      "limits": limits,
      "limits_note": "joint range [lo, hi] rad from the compiled MJCF, in `joints` order",
      "soft_limits": [_r(x) for x in soft],
      "soft_limits_note": f"limits shrunk about their centre by factor {device.SOFT_JOINT_POS_LIMIT_FACTOR} (training penalty bounds)",
      "effort_limit_Nm": [eff[j] for j in joints],
      "kp": _r([kp[j] for j in joints]),
      "kd": _r([kd[j] for j in joints]),
      "armature": _r([arm[j] for j in joints], 8),
      "action_scale": _r(device.ACTION_SCALE_VECTOR),
      "action": "joint position offset: q_target = default_pose.joint_pos + action_scale * action; tau = kp*(q_target-q) - kd*qd, clipped to effort_limit",
      "control_dt_s": task._CONTROL_TIMESTEP,  # pylint: disable=protected-access
      "control_hz": 1.0 / task._CONTROL_TIMESTEP,  # pylint: disable=protected-access
      "sim_dt_s": task._SIMULATION_TIMESTEP,  # pylint: disable=protected-access
      "motion": {
          "csv_input_fps": cfg.csv_input_fps,
          "training_npz_fps": 1.0 / task._CONTROL_TIMESTEP,  # pylint: disable=protected-access
          "csv_format": f"root_pos xyz (3) + root_quat xyzw (4) + {len(joints)} joint angles (rad), no header",
          "accepts_g1_29_csv": bool(cfg.csv_source_robot),
          "g1_29_columns_dropped": dropped,
          "joints_not_in_g1_29_csv_zero_filled": added,
          "root_pos_scale_from_g1_clip": round(float(device.CSV_ROOT_SCALE), 4),
          "note": ("A 36-column G1-29 CSV is mapped by joint name (pipeline/prep_motion.py + Playground csv_to_npz); "
                   "speed changes = input_fps * speed. Root scale shrinks height and horizontal travel about frame 0 "
                   "for shorter legs."),
      },
      "bodies": {
          "root": device.ROOT_BODY_NAME,
          "anchor": task.ANCHOR_BODY_NAME,
          "tracked": list(task.TRACKING_BODY_NAMES),
          "end_effectors": list(task.EE_BODY_NAMES),
          "imu_sensors": [device.IMU_ANG_VEL_SENSOR, device.IMU_LIN_VEL_SENSOR],
      },
      "observations": {
          "with_state_estimation": [list(t) for t in cfg.actor_obs_layout(True)],
          "without_state_estimation_NO_SE": [list(t) for t in cfg.actor_obs_layout(False)],
          "dims": [cfg.actor_obs_dim(True), cfg.actor_obs_dim(False)],
          "note": "raw values; the observation normalizer is inside policy.onnx",
      },
      "onnx": {"input": ["obs", "float32", [1, cfg.actor_obs_dim(True)]],
               "output": ["actions", "float32", [1, len(joints)]]},
  }


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--robot", required=True)
  p.add_argument("--out", required=True)
  args = p.parse_args()
  import yaml  # pylint: disable=g-import-not-at-top
  prof = build(args.robot)

  class _D(yaml.SafeDumper):
    pass

  def _flow(dumper, data):  # short numeric lists on one line
    if all(not isinstance(x, (dict, list)) for x in data) and len(data) <= 40 and all(
        isinstance(x, (int, float)) for x in data):
      return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)
    if all(isinstance(x, list) for x in data):
      return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=False)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=None)
  _D.add_representer(list, _flow)
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  with open(args.out, "w") as f:
    f.write(f"# Robot profile '{args.robot}', generated by tools/export_robot_profile.py\n"
            "# from the compiled model used for training. Do not hand-edit: regenerate.\n")
    yaml.dump(prof, f, Dumper=_D, sort_keys=False, width=120)
  print(f"wrote {args.out}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
