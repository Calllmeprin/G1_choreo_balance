"""Run a trained motion-tracking policy.onnx in plain MuJoCo (sim2sim).

Rebuilds the policy's observation exactly as the training env does
(MuJoCo Playground G1WholeBodyTracking, play mode: no noise, no pushes):

  obs = [ref joint_pos (nj), ref joint_vel (nj),
         ref torso pos in robot torso frame (3),
         ref torso rotation in robot torso frame, first 2 columns of the
           rotation matrix, row-major (6),
         IMU velocimeter (3), IMU gyro (3),
         joint_pos - default (nj), joint_vel (nj), last action (nj)]

  q_target = default + action_scale * action   (50 Hz, 4 physics steps)

Needs: pip install mujoco onnxruntime numpy pyyaml
  python run_onnx_in_mujoco.py --onnx policy.onnx --motion ref.npz [--viewer]
Reports survival and mean tracking error. Prints a FAIL line if the torso
height deviates from the reference by more than 0.25 m (the training
termination rule, simplified).
"""

from __future__ import annotations

import argparse
import os
import time

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ANCHOR = "torso_link"


def quat_conj(q):
  return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_mul(a, b):
  w1, x1, y1, z1 = a
  w2, x2, y2, z2 = b
  return np.array([
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
  ])


def quat_rotate(q, v):
  m = np.zeros(9)
  mujoco.mju_quat2Mat(m, q)
  return m.reshape(3, 3) @ v


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--xml", default=os.path.join(HERE, "g1_23_scene.xml"))
  p.add_argument("--profile", default=os.path.join(HERE, "g1_23.yaml"))
  p.add_argument("--onnx", default=os.path.join(HERE, "policy.onnx"))
  p.add_argument("--motion", default=os.path.join(HERE, "ref.npz"))
  p.add_argument("--seconds", type=float, default=None,
                 help="default: length of the motion")
  p.add_argument("--viewer", action="store_true")
  args = p.parse_args()

  with open(args.profile, encoding="utf-8") as f:
    prof = yaml.safe_load(f)
  joints = prof["joints"]
  default = np.array(prof["default_pose"]["joint_pos"])
  scale = np.array(prof["action_scale"])
  ctrl_dt, sim_dt = prof["control_dt_s"], prof["sim_dt_s"]

  model = mujoco.MjModel.from_xml_path(args.xml)
  model.opt.timestep = sim_dt
  data = mujoco.MjData(model)
  decim = int(round(ctrl_dt / sim_dt))
  qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in joints])
  vadr = np.array([model.jnt_dofadr[model.joint(j).id] for j in joints])
  act = np.array([model.actuator(j).id for j in joints])  # actuators named after joints
  anchor = model.body(ANCHOR).id
  s_lin = model.sensor("imu_lin_vel").adr[0]
  s_ang = model.sensor("imu_ang_vel").adr[0]

  m = np.load(args.motion)
  ref_jp, ref_jv = m["joint_pos"], m["joint_vel"]
  ref_bp, ref_bq = m["body_pos_w"], m["body_quat_w"]   # body index = body id - 1
  if ref_jp.shape[1] < len(joints):
    # e.g. an r1 motion on r1_26: the extra joints (head) come last; hold 0.
    pad = len(joints) - ref_jp.shape[1]
    print(f"motion has {ref_jp.shape[1]} joints, model {len(joints)}: last {pad} held at 0")
    ref_jp = np.pad(ref_jp, ((0, 0), (0, pad)))
    ref_jv = np.pad(ref_jv, ((0, 0), (0, pad)))
  T = ref_jp.shape[0]
  steps = T if args.seconds is None else min(T, int(args.seconds / ctrl_dt))

  # Start on the reference, frame 0 (play mode).
  data.qpos[:3] = ref_bp[0, 0]
  data.qpos[3:7] = ref_bq[0, 0]
  data.qpos[qadr] = ref_jp[0]
  data.qvel[vadr] = ref_jv[0]
  mujoco.mj_forward(model, data)

  sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
  meta = sess.get_modelmeta()
  if (meta.custom_metadata_map.get("bearhuss.obs_layout") == "kit"
      or "kit I/O adapter from" in (meta.description or "")):
    # Organizer-layout deliverable: same width can still mean another order.
    raise SystemExit(f"{args.onnx} takes the KIT's input layout; this script"
                     " builds ours. Run it on policy_train_layout.onnx.")
  in_name = sess.get_inputs()[0].name
  width = sess.get_inputs()[0].shape[1]
  last = np.zeros(len(joints), dtype=np.float32)

  def obs(t):
    a_pos, a_quat = data.xpos[anchor], data.xquat[anchor]
    r_pos, r_quat = ref_bp[t, anchor - 1], ref_bq[t, anchor - 1]
    qinv = quat_conj(a_quat)
    pos_b = quat_rotate(qinv, r_pos - a_pos)
    rot_b = np.zeros(9)
    mujoco.mju_quat2Mat(rot_b, quat_mul(qinv, r_quat))
    ori6 = rot_b.reshape(3, 3)[:, :2].reshape(-1)
    parts = [ref_jp[t], ref_jv[t], pos_b, ori6,
             data.sensordata[s_lin:s_lin + 3], data.sensordata[s_ang:s_ang + 3],
             data.qpos[qadr] - default, data.qvel[vadr], last]
    if width == 2 * len(joints) + 6 + 3 + 3 * len(joints):  # NO_SE policy
      parts = [parts[0], parts[1], parts[3], parts[5], parts[6], parts[7], parts[8]]
    o = np.concatenate(parts).astype(np.float32)[None]
    assert o.shape[1] == width, (o.shape, width)
    return o

  viewer = None
  if args.viewer:
    import importlib  # pylint: disable=g-import-not-at-top
    viewer = importlib.import_module("mujoco.viewer").launch_passive(model, data)

  errs, fell = [], None
  for t in range(steps):
    a = sess.run(None, {in_name: obs(t)})[0][0]
    last = a.astype(np.float32)
    data.ctrl[act] = default + scale * a
    for _ in range(decim):
      mujoco.mj_step(model, data)
    tn = min(t + 1, T - 1)
    dz = abs(data.xpos[anchor][2] - ref_bp[tn, anchor - 1][2])
    errs.append(np.linalg.norm(data.xpos[anchor] - ref_bp[tn, anchor - 1]))
    if dz > 0.25 and fell is None:
      fell = (t + 1) * ctrl_dt
      print(f"FAIL: torso height off by {dz:.2f} m at {fell:.2f} s")
      break
    if viewer is not None:
      viewer.sync()
      time.sleep(ctrl_dt)
  dur = len(errs) * ctrl_dt
  print(f"{'FELL' if fell else 'OK'}: ran {dur:.2f} s of {steps * ctrl_dt:.2f} s;"
        f" mean torso position error {np.mean(errs):.3f} m (max {np.max(errs):.3f})")
  return 1 if fell else 0


if __name__ == "__main__":
  raise SystemExit(main())
