"""FAKE organizer evaluation script (rehearsal, written by our team 11 Dec).

Imitates what an organizer "shared MuJoCo eval env" probably does: load THEIR
robot MJCF, build the observation from THEIR spec (spec/io_spec_*.json) with
THEIR own code (deliberately NOT our repo's code), run the submitted ONNX at
the policy rate with a torque-level PD loop, and score motion tracking.

  python eval/evaluate.py --spec spec/io_spec_v1_g1_23_beyondmimic.json \
      --onnx policy.onnx --motion motion.npz [--seconds 20] [--json out.json]

Every convention here is a GUESS: IMU site, frames, PD loop, fall rule,
score formula. Options to test our sensitivity to the guesses:
  --gains spec|unitree_rl_gym   PD gains from the spec, or Unitree's legged_gym
                                G1 values (legs only; arms keep spec gains)
  --latency_steps N             policy action applied N control steps late
  --obs_noise S                 gaussian noise (std S) on every obs entry
  --sim_dt / --policy_hz        other timing than the spec

Needs: numpy, mujoco, onnxruntime.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import mujoco
import numpy as np
import onnxruntime as ort

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Unitree legged_gym G1 gains (public repo values, legs only). GUESS of what an
# organizer might use instead of team-specific gains.
UNITREE_RL_GYM = {"hip_yaw": (100, 2), "hip_roll": (100, 2), "hip_pitch": (100, 2),
                  "knee": (150, 4), "ankle": (40, 2)}


def rotmat(q_wxyz: np.ndarray) -> np.ndarray:
  m = np.zeros(9)
  mujoco.mju_quat2Mat(m, q_wxyz)
  return m.reshape(3, 3)


class Robot:
  """MJCF + torque PD + sensors, by joint NAME (never by index)."""

  def __init__(self, spec: dict, args):
    r = spec["robot"]
    self.model = mujoco.MjModel.from_xml_path(os.path.join(KIT, r["mjcf"]))
    self.model.opt.timestep = args.sim_dt or spec["control"]["sim_dt"]
    self.data = mujoco.MjData(self.model)
    self.joints = r["actuated_joints"]
    m = self.model
    self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in self.joints])
    self.vadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in self.joints])
    # Motor actuator driving each joint (actuator transmission target = joint id).
    by_joint = {int(m.actuator_trnid[i, 0]): i for i in range(m.nu)}
    self.act = np.array([by_joint[m.joint(j).id] for j in self.joints])
    self.tau_lim = np.abs(m.actuator_ctrlrange[self.act]).max(axis=1)
    self.kp = np.array([r["pd_gains"]["kp"][j] for j in self.joints], dtype=float)
    self.kd = np.array([r["pd_gains"]["kd"][j] for j in self.joints], dtype=float)
    if args.gains == "unitree_rl_gym":
      for i, j in enumerate(self.joints):
        for key, (p, d) in UNITREE_RL_GYM.items():
          if key in j:
            self.kp[i], self.kd[i] = p, d
    self.default = np.array([r["default_joint_pos"][j] for j in self.joints])
    self.imu = m.site(r["imu_site"]).id
    self.anchor = m.body(r["anchor_body"]).id
    self.gyro = m.sensor_adr[[i for i in range(m.nsensor)
                              if m.sensor_type[i] == mujoco.mjtSensor.mjSENS_GYRO
                              and m.sensor_objid[i] == self.imu][0]]

  # --- sensors -----------------------------------------------------------------
  def imu_rot(self):
    return self.data.site_xmat[self.imu].reshape(3, 3)

  def lin_vel_imu(self):
    v = np.zeros(6)  # [ang, lin] in the site's local frame
    mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self.imu, v, 1)
    return v[3:]

  def ang_vel_imu(self):
    return self.data.sensordata[self.gyro:self.gyro + 3].copy()

  def quat_wxyz(self):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, self.data.site_xmat[self.imu])
    return q if q[0] >= 0 else -q

  def q(self):
    return self.data.qpos[self.qadr].copy()

  def qd(self):
    return self.data.qvel[self.vadr].copy()

  def step_pd(self, target, decim):
    for _ in range(decim):
      tau = self.kp * (target - self.q()) - self.kd * self.qd()
      self.data.ctrl[:] = 0.0
      self.data.ctrl[self.act] = np.clip(tau, -self.tau_lim, self.tau_lim)
      mujoco.mj_step(self.model, self.data)


class Motion:
  """Submitted motion.npz (motion_format.md), re-ordered to the spec's joints."""

  def __init__(self, path: str, joints: list[str], hz: float):
    m = np.load(path, allow_pickle=False)
    if abs(float(m["fps"]) - hz) > 1e-6:
      raise SystemExit(f"motion fps {float(m['fps'])} != policy rate {hz} (motion_format.md)")
    names = [str(n) for n in m["joint_names"]]
    missing = [j for j in joints if j not in names]
    if missing:
      raise SystemExit(f"motion lacks joints {missing}")
    idx = [names.index(j) for j in joints]
    self.jp, self.jv = m["joint_pos"][:, idx], m["joint_vel"][:, idx]
    self.root_pos, self.root_quat = m["root_pos_w"], m["root_quat_w"]
    self.anc_pos, self.anc_quat = m["anchor_pos_w"], m["anchor_quat_w"]
    self.T = self.jp.shape[0]


class ObsBuilder:
  """Spec terms -> one flat float32 vector, with history if the spec has one."""

  def __init__(self, spec: dict, robot: Robot, motion: Motion, noise: float, rng):
    o = spec["observation"]
    self.terms, self.robot, self.motion = o["terms"], robot, motion
    h = o.get("history", {"length": 1})
    self.H, self.layout = h["length"], h.get("layout", "frame_major")
    self.newest_first = h.get("order", "oldest_first") == "newest_first"
    self.init = h.get("init", "repeat_first")
    self.frames: list[list[np.ndarray]] = []
    self.last_action = np.zeros(len(robot.joints))
    self.noise, self.rng = noise, rng

  def term(self, t: dict, k: int) -> np.ndarray:
    r, mo, n = self.robot, self.motion, t["name"]
    if n == "base_lin_vel":
      v = r.lin_vel_imu()
    elif n == "base_ang_vel":
      v = r.ang_vel_imu()
    elif n == "projected_gravity":
      v = r.imu_rot().T @ np.array([0.0, 0.0, -1.0])
    elif n == "base_quat":
      q = r.quat_wxyz()
      v = q[[1, 2, 3, 0]] if t.get("quat_order", "wxyz") == "xyzw" else q
    elif n == "joint_pos":
      v = r.q() - r.default
    elif n == "joint_pos_abs":
      v = r.q()
    elif n == "joint_vel":
      v = r.qd()
    elif n == "last_action":
      v = self.last_action
    elif n == "ref_joint_pos":
      v = mo.jp[k]
    elif n == "ref_joint_vel":
      v = mo.jv[k]
    elif n in ("ref_anchor_pos_b", "ref_anchor_ori_b"):
      a_pos, a_rot = r.data.xpos[r.anchor], r.data.xmat[r.anchor].reshape(3, 3)
      if n == "ref_anchor_pos_b":
        v = a_rot.T @ (mo.anc_pos[k] - a_pos)
      else:
        v = (a_rot.T @ rotmat(mo.anc_quat[k]))[:, :2].reshape(-1)
    elif n == "motion_phase":
      ph = 2 * np.pi * k / mo.T
      v = np.array([np.sin(ph), np.cos(ph)])
    else:
      raise SystemExit(f"evaluate.py: unknown term {n}")
    v = np.asarray(v, dtype=np.float64) * t.get("scale", 1.0)
    if "clip" in t:
      v = np.clip(v, -t["clip"], t["clip"])
    assert v.shape == (t["dim"],), (n, v.shape, t["dim"])
    return v

  def __call__(self, k: int) -> np.ndarray:
    frame = [self.term(t, k) for t in self.terms]
    if not self.frames:
      self.frames = [frame if self.init == "repeat_first" else [np.zeros_like(x) for x in frame]
                     for _ in range(self.H)]
    self.frames = self.frames[1:] + [frame]           # oldest ... newest
    fr = self.frames[::-1] if self.newest_first else self.frames
    if self.layout == "frame_major":
      vec = np.concatenate([x for f in fr for x in f])
    else:                                             # term_major
      vec = np.concatenate([f[i] for i in range(len(self.terms)) for f in fr])
    if self.noise:
      vec = vec + self.rng.normal(0, self.noise, vec.shape)
    return vec.astype(np.float32)


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--spec", required=True)
  ap.add_argument("--onnx", required=True)
  ap.add_argument("--motion", required=True)
  ap.add_argument("--seconds", type=float, default=None)
  ap.add_argument("--gains", choices=["spec", "unitree_rl_gym"], default="spec")
  ap.add_argument("--latency_steps", type=int, default=0)
  ap.add_argument("--obs_noise", type=float, default=0.0)
  ap.add_argument("--sim_dt", type=float, default=None)
  ap.add_argument("--policy_hz", type=float, default=None)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--json")
  a = ap.parse_args()
  spec = json.load(open(a.spec))
  hz = a.policy_hz or spec["control"]["policy_hz"]
  robot = Robot(spec, a)
  decim = max(1, int(round(1.0 / hz / robot.model.opt.timestep)))
  motion = Motion(a.motion, robot.joints, spec["control"]["policy_hz"])
  obs = ObsBuilder(spec, robot, motion, a.obs_noise, np.random.default_rng(a.seed))

  sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
  i_name, o_name = spec["observation"]["tensor_name"], spec["action"]["tensor_name"]
  assert [x.name for x in sess.get_inputs()] == [i_name], [x.name for x in sess.get_inputs()]
  assert o_name in [x.name for x in sess.get_outputs()]

  # Start on the reference, frame 0 (pose + joint velocities).
  d = robot.data
  d.qpos[:3], d.qpos[3:7] = motion.root_pos[0], motion.root_quat[0]
  d.qpos[robot.qadr], d.qvel[robot.vadr] = motion.jp[0], motion.jv[0]
  mujoco.mj_forward(robot.model, d)

  act = spec["action"]
  scale = act.get("scale", 1.0)
  if isinstance(scale, dict):
    scale = np.array([scale[j] for j in robot.joints])
  steps = motion.T if a.seconds is None else min(motion.T, int(a.seconds * hz))
  pending = [np.zeros(len(robot.joints))] * a.latency_steps
  jerr, aerr, inf_ms, fell = [], [], [], None
  # Hold the pose for the delayed steps instead of a zero action (offset type).
  for k in range(steps):
    x = obs(min(k, motion.T - 1))
    t0 = time.perf_counter()
    y = sess.run([o_name], {i_name: x[None]})[0][0].astype(np.float64)
    inf_ms.append(1000 * (time.perf_counter() - t0))
    if not np.all(np.isfinite(y)):
      print(f"FAIL: non-finite action at step {k}"); fell = k / hz; break
    obs.last_action = y
    pending.append(y)
    y = pending.pop(0)
    if act["type"] == "position_offset":
      target = robot.default + scale * y
    elif act["type"] == "position_absolute":
      target = y if k >= a.latency_steps else robot.q()
    else:
      raise SystemExit(f"unknown action type {act['type']}")
    robot.step_pd(target, decim)
    kn = min(k + 1, motion.T - 1)
    jerr.append(np.abs(robot.q() - motion.jp[kn]).mean())
    aerr.append(np.linalg.norm(d.xpos[robot.anchor] - motion.anc_pos[kn]))
    dz = abs(d.xpos[robot.anchor][2] - motion.anc_pos[kn][2])
    if dz > 0.25 or d.qpos[2] < 0.3:
      fell = (k + 1) / hz
      print(f"FALL at {fell:.2f} s (torso height error {dz:.2f} m)")
      break
  ran = len(jerr) / hz
  surv = ran / (steps / hz)
  res = {"survival": round(surv, 4), "ran_s": round(ran, 2), "of_s": round(steps / hz, 2),
         "mean_joint_err_rad": round(float(np.mean(jerr)), 4) if jerr else None,
         "mean_anchor_err_m": round(float(np.mean(aerr)), 4) if aerr else None,
         "inference_ms_p50": round(float(np.median(inf_ms)), 3) if inf_ms else None,
         "inference_ms_p99": round(float(np.percentile(inf_ms, 99)), 3) if inf_ms else None,
         "score": round(100 * surv * float(np.exp(-np.mean(jerr) / 0.1)), 2) if jerr else 0.0,
         "gains": a.gains, "latency_steps": a.latency_steps, "obs_noise": a.obs_noise,
         "sim_dt": robot.model.opt.timestep, "policy_hz": hz}
  print(("FELL " if fell else "OK   ") + json.dumps(res))
  if a.json:
    json.dump(res, open(a.json, "w"), indent=2)
  return 1 if fell else 0


if __name__ == "__main__":
  sys.exit(main())
