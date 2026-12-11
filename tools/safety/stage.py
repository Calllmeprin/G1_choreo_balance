"""Stage show: stand -> blend into the clip -> clip -> blend out -> stand still.

On stage the robot does not start mid-dance with the reference's velocity: it
stands in its default pose, the dance starts, and at the end it has to come
back to a stable stance and hold it. `staged_motion()` builds that as a new
reference (same keys and layout as ref.npz), so `sim.rollout()` runs it
unchanged; the robot starts at frame 0, which is the standing pose.

Scenario fields (default.yaml), all seconds:
  stage: {hold_in_s: 1.0, ramp_in_s: 2.0, ramp_out_s: 2.0, hold_s: 5.0}

Standing frames = profile default_pose joints, root at the clip's first/last
pelvis xy and heading, root height chosen so the lowest foot is as low as in
the clip's first/last frame. Blends interpolate root position (linear), root
orientation (slerp) and joints (linear) with a smoothstep in time; body poses
come from forward kinematics of the training model, velocities from finite
differences.
"""

from __future__ import annotations

import os
import sys

import mujoco
import numpy as np

if __name__ == "__main__":   # run as a script: make `tools` importable
  sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
      os.path.abspath(__file__)))))
from tools.safety import sim  # pylint: disable=wrong-import-position


def _smoothstep(n: int) -> np.ndarray:
  x = (np.arange(1, n + 1)) / n
  return x * x * (3 - 2 * x)


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
  out = np.zeros(4)
  if np.dot(q0, q1) < 0:
    q1 = -q1
  dq = np.zeros(3)
  mujoco.mju_subQuat(dq, q1, q0)           # q1 = q0 * exp(dq)
  out[:] = q0
  mujoco.mju_quatIntegrate(out, dq, t)
  return out


def _ang_vel_w(quat: np.ndarray, dt: float) -> np.ndarray:
  """World angular velocity [T, B, 3] from body quats by forward differences."""
  T, B, _ = quat.shape
  out = np.zeros((T, B, 3))
  dq, mat = np.zeros(3), np.zeros(9)
  for t in range(T - 1):
    for b in range(B):
      mujoco.mju_subQuat(dq, quat[t + 1, b], quat[t, b])   # local frame of t
      mujoco.mju_quat2Mat(mat, quat[t, b])
      out[t, b] = mat.reshape(3, 3) @ dq / dt
  out[-1] = out[-2] if T > 1 else 0.0
  return out


class _FK:
  """Forward kinematics on the training model: qpos -> body poses (npz order)."""

  def __init__(self, train_xml: str, prof: dict, n_bodies: int):
    self.m = mujoco.MjModel.from_xml_path(train_xml)
    self.d = mujoco.MjData(self.m)
    self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(j).id]
                          for j in prof["joints"]])
    free = [j for j in range(self.m.njnt)
            if self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
    self.rq = int(self.m.jnt_qposadr[free])
    self.nb = n_bodies
    names = [self.m.body(b).name for b in range(self.m.nbody)]
    self.feet = [i - 1 for i, n in enumerate(names) if "ankle_roll" in n]

  def poses(self, root_pos, root_quat, jp):
    d = self.d
    d.qpos[:] = self.m.qpos0
    d.qpos[self.rq:self.rq + 3] = root_pos
    d.qpos[self.rq + 3:self.rq + 7] = root_quat
    d.qpos[self.qadr] = jp
    mujoco.mj_kinematics(self.m, d)
    return d.xpos[1:1 + self.nb].copy(), d.xquat[1:1 + self.nb].copy()


def _standing_root(fk: _FK, default: np.ndarray, ref_bp: np.ndarray,
                   ref_root_pos: np.ndarray, ref_root_quat: np.ndarray, z0: float):
  """Root pose of the default stance under a clip frame (same xy, heading, floor)."""
  yaw = sim.yaw_quat(ref_root_quat)
  pos = np.array([ref_root_pos[0], ref_root_pos[1], z0])
  bp, _ = fk.poses(pos, yaw, default)
  if fk.feet:
    pos[2] += ref_bp[fk.feet, 2].min() - bp[fk.feet, 2].min()
  return pos, yaw


def staged_motion(motion: dict, train_xml: str, prof: dict, stage: dict,
                  pelvis_idx: int = 0, seconds: float | None = None) -> dict:
  """Returns a new reference: [hold_in][ramp_in][clip][ramp_out][hold].

  `seconds` cuts the clip first (so --seconds still ends with a blend out).
  Adds key `phase` (int per frame: 0 hold_in, 1 ramp_in, 2 clip, 3 ramp_out,
  4 hold) for per-phase reporting.
  """
  dt = float(prof["control_dt_s"])
  jp_c, jv_c = motion["joint_pos"], motion["joint_vel"]
  bp_c, bq_c = motion["body_pos_w"], motion["body_quat_w"]
  T = jp_c.shape[0]
  if seconds is not None:
    T = min(T, int(seconds / dt) + 1)
  jp_c, jv_c, bp_c, bq_c = jp_c[:T], jv_c[:T], bp_c[:T], bq_c[:T]
  nb = bp_c.shape[1]
  fk = _FK(train_xml, prof, nb)
  default = np.array(prof["default_pose"]["joint_pos"], float)
  z0 = float(prof["default_pose"]["root_pos"][2])

  s_pos, s_quat = _standing_root(fk, default, bp_c[0], bp_c[0, pelvis_idx],
                                 bq_c[0, pelvis_idx], z0)
  e_pos, e_quat = _standing_root(fk, default, bp_c[-1], bp_c[-1, pelvis_idx],
                                 bq_c[-1, pelvis_idx], z0)

  def n_of(key, dflt):
    return max(0, int(round(float(stage.get(key, dflt)) / dt)))

  n_hold_in, n_in = n_of("hold_in_s", 1.0), max(1, n_of("ramp_in_s", 2.0))
  n_out, n_hold = max(1, n_of("ramp_out_s", 2.0)), n_of("hold_s", 5.0)

  root, rquat, joints, phase = [], [], [], []

  def add(p, q, j, ph):
    root.append(p)
    rquat.append(q)
    joints.append(j)
    phase.append(ph)

  for _ in range(n_hold_in):
    add(s_pos, s_quat, default, 0)
  for a in _smoothstep(n_in)[:-1]:     # last blend frame == clip frame 0
    add((1 - a) * s_pos + a * bp_c[0, pelvis_idx],
        _slerp(s_quat, bq_c[0, pelvis_idx], a), (1 - a) * default + a * jp_c[0], 1)
  n_pre = len(phase)
  for a in _smoothstep(n_out):
    add((1 - a) * bp_c[-1, pelvis_idx] + a * e_pos,
        _slerp(bq_c[-1, pelvis_idx], e_quat, a), (1 - a) * jp_c[-1] + a * default, 3)
  for _ in range(n_hold):
    add(e_pos, e_quat, default, 4)

  syn_bp, syn_bq = [], []
  for p, q, j in zip(root, rquat, joints):
    b, bq = fk.poses(p, q, j)
    syn_bp.append(b)
    syn_bq.append(bq)
  syn_bp, syn_bq, syn_jp = np.array(syn_bp), np.array(syn_bq), np.array(joints)

  out = {
      "joint_pos": np.concatenate([syn_jp[:n_pre], jp_c, syn_jp[n_pre:]]),
      "body_pos_w": np.concatenate([syn_bp[:n_pre], bp_c, syn_bp[n_pre:]]),
      "body_quat_w": np.concatenate([syn_bq[:n_pre], bq_c, syn_bq[n_pre:]]),
      "phase": np.concatenate([np.array(phase[:n_pre], int), np.full(T, 2),
                               np.array(phase[n_pre:], int)]),
  }
  # Velocities: the clip's own inside the clip, finite differences elsewhere.
  jv = np.gradient(out["joint_pos"], dt, axis=0)
  jv[n_pre:n_pre + T] = jv_c
  out["joint_vel"] = jv
  if "body_lin_vel_w" in motion:
    lv = np.gradient(out["body_pos_w"], dt, axis=0)
    lv[n_pre:n_pre + T] = motion["body_lin_vel_w"][:T]
    out["body_lin_vel_w"] = lv
  if "body_ang_vel_w" in motion:
    av = _ang_vel_w(out["body_quat_w"], dt)
    av[n_pre:n_pre + T] = motion["body_ang_vel_w"][:T]
    out["body_ang_vel_w"] = av
  if "fps" in motion:
    out["fps"] = motion["fps"]
  return out


PHASES = ("hold_in", "ramp_in", "clip", "ramp_out", "hold")


def phase_at(motion: dict, step: int) -> str:
  """Name of the stage phase at control step `step` ('clip' if not staged)."""
  ph = motion.get("phase")
  if ph is None:
    return "clip"
  return PHASES[int(ph[min(step, len(ph) - 1)])]


def main(argv=None) -> int:
  """Writes a staged clip as a new ref.npz, e.g. to TRAIN on it.

    python tools/safety/stage.py --robot r1 --train_xml r1_scene.xml \
        --motion ref.npz --out ref_staged.npz --hold_in_s 1 --ramp_in_s 2 \
        --ramp_out_s 2 --hold_s 3

  Then check it with tools/safety/check_motion.py before training. The output
  has the same keys as the input plus `phase` (0..4 per frame).
  """
  import argparse  # pylint: disable=g-import-not-at-top
  import yaml  # pylint: disable=g-import-not-at-top
  p = argparse.ArgumentParser(description=main.__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--robot")
  p.add_argument("--profile")
  p.add_argument("--train_xml", required=True)
  p.add_argument("--motion", required=True)
  p.add_argument("--out", required=True)
  p.add_argument("--seconds", type=float, help="cut the clip first")
  for k, v in (("hold_in_s", 1.0), ("ramp_in_s", 2.0), ("ramp_out_s", 2.0),
               ("hold_s", 5.0)):
    p.add_argument(f"--{k}", type=float, default=v)
  a = p.parse_args(argv)
  repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
  path = a.profile or os.path.join(repo, "robots", "profiles", f"{a.robot}.yaml")
  with open(path, encoding="utf-8") as f:
    prof = yaml.safe_load(f)
  mo = dict(np.load(a.motion))
  nj_in = mo["joint_pos"].shape[1]
  mo = sim.load_motion(a.motion, len(prof["joints"]))
  out = staged_motion(mo, a.train_xml, prof,
                      {k: getattr(a, k) for k in ("hold_in_s", "ramp_in_s",
                                                  "ramp_out_s", "hold_s")},
                      seconds=a.seconds)
  # keep the input's joint count (an r1 clip stays 24 wide for r1 training)
  out["joint_pos"], out["joint_vel"] = out["joint_pos"][:, :nj_in], out["joint_vel"][:, :nj_in]
  np.savez(a.out, **out)
  T0 = mo["joint_pos"].shape[0]
  print(f"wrote {a.out}: {T0} -> {out['joint_pos'].shape[0]} frames "
        f"({out['joint_pos'].shape[0] * prof['control_dt_s']:.1f} s), keys {sorted(out)}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
