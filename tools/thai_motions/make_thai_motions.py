"""Procedural Thai-dance-like G1-23 test motions (our own keyframes, no mocap).

Keyframes (arm joints, pelvis height, foot poses, weight shift) are written by
hand below, blended with a minimum-jerk profile, and solved per frame with mink
IK so that feet stay planted and the centre of mass stays over the support foot.
No LAFAN1, SMPL or video input. Output: native G1-23 CSV at 50 fps
(root_pos3, root_quat_xyzw4, 23 joints).

Run with a Python that has mujoco + mink + scipy:
  ~/src/mp_retarget/.venv/bin/python tools/thai_motions/make_thai_motions.py \
      --xml <g1_23_scene.xml> --out ~/clips/thai_1214
"""
import argparse
import copy
import json
import os

import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

FPS = 50.0
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")


def arm(pitch, roll, yaw, elbow, wrist):
  """Arm pose in LEFT-arm signs; the right arm mirrors roll, yaw and wrist."""
  return np.array([pitch, roll, yaw, elbow, wrist], float)


# Arm vocabulary (approximate classical-dance shapes).
REST = arm(0.2, 0.2, 0.0, 0.6, 0.0)
WONG_LOW = arm(0.1, 0.55, 0.1, 0.5, 0.6)     # low curve beside the hips
WONG_MID = arm(-0.2, 1.25, 0.3, 0.4, 1.0)    # curve at shoulder level
WONG_HIGH = arm(-0.6, 1.45, 0.9, 0.1, 1.3)   # curve near head level
FRONT = arm(-0.9, 0.35, -0.2, 0.3, -0.8)     # hand presented in front
CHEST = arm(-0.3, 0.42, -0.15, -0.1, 0.8)  # hand near the chest
BACK = arm(0.8, 0.45, 0.0, 1.0, -1.2)        # hand swept behind
SIDE = arm(0.0, 1.35, 0.0, 1.4, -1.2)        # extended to the side
SWAP = {"l": "r", "r": "l"}


class Clip:
  """Builds a keyframe list. Each step changes some values from the last pose."""

  def __init__(self):
    self.pose = dict(l=REST, r=REST, waist=0.0, z=0.0, pitch=0.0, yaw=0.0,
                     weight=0.0,  # -1 = over right foot, +1 = over left foot
                     lf=np.array([0.0, 0.0, 0.0, 0.0, 0.0]),  # dx, dy, dz, yaw, pitch
                     rf=np.array([0.0, 0.0, 0.0, 0.0, 0.0]))
    self.keys = [(0.0, copy.deepcopy(self.pose))]

  def to(self, move_s, hold_s=0.0, **kw):
    t = self.keys[-1][0]
    for k, v in kw.items():
      self.pose[k] = np.asarray(v, float) if k in ("l", "r", "lf", "rf") else v
    self.keys.append((t + move_s, copy.deepcopy(self.pose)))
    if hold_s > 0:
      self.keys.append((t + move_s + hold_s, copy.deepcopy(self.pose)))
    return self

  def sample(self):
    times = np.array([t for t, _ in self.keys])
    for n in range(int(round(times[-1] * FPS)) + 1):
      t = n / FPS
      i = min(np.searchsorted(times, t, side="right") - 1, len(times) - 2)
      u = np.clip((t - times[i]) / (times[i + 1] - times[i]), 0, 1)
      s = u * u * u * (10 - 15 * u + 6 * u * u)  # minimum jerk
      a, b = self.keys[i][1], self.keys[i + 1][1]
      yield {k: (1 - s) * a[k] + s * b[k] for k in a}


def foot(dx=0.0, dy=0.0, dz=0.0, yaw=0.0, pitch=0.0):
  return [dx, dy, dz, yaw, pitch]


def widen(c, dy, yaw, z):
  """Small-step into a wide, turned-out stance (one foot at a time)."""
  c.to(1.2, weight=-1.0)
  c.to(0.8, lf=foot(dy=dy / 2, dz=0.06, yaw=yaw / 2))
  c.to(0.8, lf=foot(dy=dy, yaw=yaw))
  c.to(1.4, weight=1.0)
  c.to(0.8, rf=foot(dy=-dy / 2, dz=0.06, yaw=-yaw / 2))
  c.to(0.8, rf=foot(dy=-dy, yaw=-yaw))
  c.to(1.2, weight=0.0, z=z)


def narrow(c):
  c.to(1.4, weight=-1.0, z=-0.09)
  c.to(0.8, lf=foot(dy=0.05, dz=0.06, yaw=0.15))
  c.to(0.8, lf=foot())
  c.to(1.4, weight=1.0)
  c.to(0.8, rf=foot(dy=-0.05, dz=0.06, yaw=-0.15))
  c.to(0.8, rf=foot())
  c.to(1.2, weight=0.0, z=0.0)


def slow_arms():
  c = Clip().to(1.0, 0.5, z=-0.02)
  c.to(2.5, 1.0, l=WONG_MID, r=WONG_LOW, waist=0.25, weight=0.4)
  c.to(2.5, 1.0, l=WONG_HIGH, r=FRONT, waist=0.4, z=-0.06)
  c.to(2.5, 0.5, l=CHEST, r=CHEST, waist=0.0, weight=0.0, z=-0.02)
  c.to(2.5, 1.0, l=WONG_LOW, r=WONG_MID, waist=-0.25, weight=-0.4)
  c.to(2.5, 1.0, l=FRONT, r=WONG_HIGH, waist=-0.4, z=-0.06)
  c.to(2.0, 0.5, l=SIDE, r=SIDE, waist=0.0, weight=0.0, z=-0.03)
  c.to(2.0, 0.5, l=BACK, r=FRONT, waist=0.3, pitch=0.08)
  c.to(2.0, 0.5, l=FRONT, r=BACK, waist=-0.3)
  c.to(2.5, 1.5, l=WONG_HIGH, r=WONG_HIGH, waist=0.0, pitch=0.0)
  c.to(2.0, 0.5, l=REST, r=REST, z=0.0)
  return c


def deep_knee():
  c = Clip().to(1.0, 0.3, z=-0.04, l=WONG_LOW, r=WONG_LOW)
  widen(c, 0.06, 0.30, -0.08)
  c.to(2.5, 1.5, z=-0.19, l=WONG_MID, r=WONG_MID)
  c.to(2.0, 0.8, weight=0.5, waist=0.25, l=WONG_HIGH, r=FRONT)
  c.to(2.5, 0.8, weight=-0.5, waist=-0.25, l=FRONT, r=WONG_HIGH)
  c.to(1.8, 0.3, weight=0.0, waist=0.0, z=-0.11, l=CHEST, r=CHEST)
  c.to(2.0, 2.0, z=-0.22, l=SIDE, r=SIDE)
  c.to(2.0, 0.5, z=-0.08, l=WONG_LOW, r=WONG_LOW)
  narrow(c)
  c.to(1.5, 0.5, l=REST, r=REST)
  return c


def single_leg():
  c = Clip().to(1.0, 0.3, z=-0.04, l=WONG_MID, r=WONG_LOW)
  for side, other, w in (("r", "l", 1.0), ("l", "r", -1.0)):
    fk, out = side + "f", (-1.0 if side == "r" else 1.0)
    # Raised behind ("yok thao"), then knee lifted to the front-side.
    c.to(2.2, weight=w, z=-0.06)
    c.to(1.5, 3.5, **{fk: foot(dx=-0.20, dy=out * 0.03, dz=0.22, pitch=0.5),
                      other: WONG_HIGH, side: BACK})
    c.to(1.5, **{fk: foot(dz=0.05), other: WONG_MID, side: WONG_LOW})
    c.to(1.5, 3.0, **{fk: foot(dx=0.10, dy=out * 0.07, dz=0.22, yaw=out * 0.35),
                      other: FRONT, side: WONG_MID})
    c.to(1.5, **{fk: foot()})
    c.to(1.5, 0.3, weight=0.0, z=-0.03, l=WONG_LOW, r=WONG_LOW)
  c.to(1.5, 0.5, l=REST, r=REST, z=0.0)
  return c


def long_hold():
  c = Clip().to(1.0, 0.5, z=-0.03)
  c.to(2.0, 5.0, l=WONG_HIGH, r=WONG_MID, waist=0.3)
  c.to(3.0, 0.0, l=WONG_MID, r=WONG_HIGH, waist=-0.3)
  c.to(0.5, 4.0)
  c.to(3.0, 5.0, weight=0.7, z=-0.10, l=SIDE, r=FRONT, waist=0.0)
  c.to(3.0, 5.0, weight=-0.7, l=FRONT, r=SIDE, pitch=0.12)
  c.to(2.0, 0.5, weight=0.0, z=-0.03, l=REST, r=REST, pitch=0.0)
  return c


def cross_leg():
  """Step one foot across in front of the other, hold, step back; both sides."""
  c = Clip().to(1.0, 0.3, z=-0.05, l=WONG_MID, r=WONG_LOW)
  for side, other, w in (("l", "r", -1.0), ("r", "l", 1.0)):
    fk, inward = side + "f", (-1.0 if side == "l" else 1.0)
    across = foot(dx=0.24, dy=inward * 0.28)
    c.to(2.0, weight=w, z=-0.07)
    c.to(1.2, **{fk: foot(dx=0.24, dy=inward * 0.04, dz=0.09)})
    c.to(1.2, **{fk: across, side: WONG_HIGH, other: FRONT})
    c.to(2.0, 3.0, weight=0.0, z=-0.11)
    c.to(1.5, 1.0, weight=-0.5 * w, **{side: SIDE, other: WONG_HIGH})
    c.to(2.0, weight=w, z=-0.07)
    c.to(1.2, **{fk: foot(dx=0.24, dy=inward * 0.04, dz=0.09)})
    c.to(1.2, **{fk: foot(), side: WONG_LOW, other: WONG_MID})
    c.to(1.5, 0.3, weight=0.0, z=-0.05)
  c.to(1.5, 0.5, l=REST, r=REST, z=0.0)
  return c


def step_tap():
  """Heel-first step forward, side step, toe touch in front and toe taps."""
  c = Clip().to(1.0, 0.3, z=-0.06, l=WONG_MID, r=WONG_LOW)
  for side, other, w in (("r", "l", 1.0), ("l", "r", -1.0)):
    fk, out = side + "f", (-1.0 if side == "r" else 1.0)
    c.to(1.6, weight=w)
    # step forward: heel first (toe up), then flat, then take the weight
    c.to(0.8, **{fk: foot(dx=0.10, dz=0.07)})
    c.to(0.7, **{fk: foot(dx=0.20, dz=0.03, pitch=-0.25), side: FRONT})
    c.to(0.6, 0.3, **{fk: foot(dx=0.20)})
    c.to(1.2, 0.8, weight=0.0, z=-0.11, **{other: WONG_HIGH})
    c.to(1.4, weight=w, z=-0.06)
    c.to(0.7, **{fk: foot(dx=0.10, dz=0.07)})
    c.to(0.7, **{fk: foot()})
    # side step, out on the diagonal and back
    c.to(0.8, **{fk: foot(dx=0.03, dy=out * 0.06, dz=0.07, yaw=out * 0.1), side: WONG_MID})
    c.to(0.7, 0.8, z=-0.10, **{fk: foot(dx=0.05, dy=out * 0.11, yaw=out * 0.2), other: WONG_LOW})
    c.to(0.8, z=-0.06, **{fk: foot(dx=0.03, dy=out * 0.06, dz=0.07, yaw=out * 0.1)})
    # toe touch in front, weight stays on the back foot, then two light taps
    c.to(0.9, 1.5, z=-0.11, **{fk: foot(dx=0.14, dz=0.045, pitch=0.35), side: CHEST, other: WONG_HIGH})
    for _ in range(2):
      c.to(0.4, **{fk: foot(dx=0.14, dz=0.09, pitch=0.2)})
      c.to(0.4, 0.2, **{fk: foot(dx=0.14, dz=0.045, pitch=0.35)})
    c.to(0.6, **{fk: foot(dx=0.08, dz=0.07)})
    c.to(0.7, **{fk: foot()})
    c.to(1.2, 0.2, weight=0.0, l=WONG_LOW, r=WONG_LOW)
  c.to(1.5, 0.5, l=REST, r=REST, z=0.0)
  return c


def kick_back():
  """Push off behind with the ball of the foot, then fold the shin up behind."""
  c = Clip().to(1.0, 0.3, z=-0.05, l=WONG_MID, r=WONG_LOW)
  for side, other, w in (("r", "l", 1.0), ("l", "r", -1.0), ("r", "l", 1.0), ("l", "r", -1.0)):
    fk, out = side + "f", (-1.0 if side == "r" else 1.0)
    c.to(1.8, weight=w, z=-0.08, pitch=0.05)
    c.to(0.7, **{fk: foot(dx=-0.16, dz=0.08, pitch=0.3)})
    c.to(0.5, 0.2, **{fk: foot(dx=-0.18, dz=0.045, pitch=0.4)})   # kra thung
    c.to(0.9, 1.5, z=-0.05, pitch=0.12,
         **{fk: foot(dx=-0.24, dy=out * 0.04, dz=0.25, pitch=0.9), other: WONG_HIGH, side: BACK})
    c.to(1.0, **{fk: foot(dx=-0.10, dz=0.07, pitch=0.2)})
    c.to(0.8, **{fk: foot()}, pitch=0.0)
    c.to(1.2, 0.2, weight=0.0, z=-0.04, l=WONG_LOW, r=WONG_MID)
  c.to(1.5, 0.5, l=REST, r=REST, z=0.0)
  return c


def quick_feet():
  """Quick small alternating steps in place, in bent knees, at two tempos."""
  c = Clip().to(1.0, 0.5, z=-0.10, l=WONG_LOW, r=WONG_LOW)
  for beat, arms in ((0.35, (WONG_MID, WONG_LOW)), (0.25, (FRONT, WONG_HIGH)),
                     (0.35, (WONG_LOW, WONG_MID)), (0.25, (WONG_HIGH, FRONT))):
    c.to(1.5, 0.5, l=arms[0], r=arms[1], weight=0.0)
    for _ in range(8):
      for fk, w in (("lf", -0.55), ("rf", 0.55)):
        c.to(beat / 2, weight=w, **{fk: foot(dz=0.04, pitch=0.15)})
        c.to(beat / 2, **{fk: foot()})
    c.to(0.6, 0.6, weight=0.0)
  c.to(1.5, 0.5, l=REST, r=REST, z=0.0)
  return c


CLIPS = {"thai_slow_arms": slow_arms, "thai_deep_knee": deep_knee,
         "thai_single_leg": single_leg, "thai_cross_leg": cross_leg,
         "thai_long_hold": long_hold, "thai_step_tap": step_tap,
         "thai_kick_back": kick_back, "thai_quick_feet": quick_feet}


def solve(model, clip):
  jid = {model.joint(j).name: j for j in range(model.njnt)}
  qadr = lambda n: model.jnt_qposadr[jid[n]]
  q0 = np.zeros(model.nq)
  q0[2], q0[3] = 0.76, 1.0
  for side, sg in (("left", 1.0), ("right", -1.0)):
    for name, v in (("hip_pitch", -0.312), ("knee", 0.669), ("ankle_pitch", -0.363)):
      q0[qadr(f"{side}_{name}_joint")] = v
    for name, v in zip(ARM, REST):
      q0[qadr(f"{side}_{name}_joint")] = v * (sg if name in ("shoulder_roll", "shoulder_yaw", "wrist_roll") else 1.0)
  cfg = mink.Configuration(model)
  cfg.update(q0)
  floor_z = min(cfg.data.site("left_foot").xpos[2], cfg.data.site("right_foot").xpos[2])
  q0[2] -= floor_z - 0.009  # same foot-site height as the other G1 clips
  cfg.update(q0)
  base_z = q0[2]
  ankle0, site_off = {}, {}
  for side in ("left", "right"):
    body = cfg.data.body(f"{side}_ankle_roll_link")
    ankle0[side] = body.xpos.copy()
    site_off[side] = cfg.data.site(f"{side}_foot").xpos - body.xpos

  pelvis = mink.FrameTask("pelvis", "body", position_cost=np.array([0.0, 0.0, 8.0]), orientation_cost=2.0)
  feet = {s: mink.FrameTask(f"{s}_ankle_roll_link", "body", position_cost=30.0, orientation_cost=4.0)
          for s in ("left", "right")}
  com = mink.ComTask(cost=np.array([15.0, 15.0, 0.0]))
  cost = np.full(model.nv, 0.02)
  cost[:6] = 0.0
  for n, j in jid.items():
    if any(k in n for k in ARM) or n == "waist_yaw_joint":
      cost[model.jnt_dofadr[j]] = 5.0
  posture = mink.PostureTask(model, cost=cost)
  limits = [mink.ConfigurationLimit(model, min_distance_from_limits=0.03)]

  rows, com_err, foot_err = [], [], []
  for p in clip.sample():
    q_ref = q0.copy()
    for side, sg, key in (("left", 1.0, "l"), ("right", -1.0, "r")):
      for i, name in enumerate(ARM):
        mirror = sg if name in ("shoulder_roll", "shoulder_yaw", "wrist_roll") else 1.0
        j = jid[f"{side}_{name}_joint"]
        lo, hi = model.jnt_range[j]
        q_ref[model.jnt_qposadr[j]] = np.clip(p[key][i] * mirror, lo + 0.08, hi - 0.08)
    q_ref[qadr("waist_yaw_joint")] = p["waist"]
    posture.set_target(q_ref)
    pelvis.set_target(mink.SE3.from_rotation_and_translation(
        mink.SO3.from_matrix(R.from_euler("ZY", [p["yaw"], p["pitch"]]).as_matrix()),
        np.array([0.0, 0.0, base_z + p["z"]])))
    centre = {}
    for side, key in (("left", "lf"), ("right", "rf")):
      dx, dy, dz, yaw, pitch = p[key]
      rot = R.from_euler("ZY", [yaw, pitch])
      pos = ankle0[side] + np.array([dx, dy, dz])
      feet[side].set_target(mink.SE3.from_rotation_and_translation(
          mink.SO3.from_matrix(rot.as_matrix()), pos))
      centre[side] = (pos + R.from_euler("Z", yaw).apply(site_off[side]))[:2]
    w = 0.5 * (p["weight"] + 1.0)
    target = w * centre["left"] + (1 - w) * centre["right"]
    com.set_target(np.array([target[0], target[1], 0.0]))
    for _ in range(12 if rows else 200):
      vel = mink.solve_ik(cfg, [pelvis, posture, com, *feet.values()], 1 / FPS,
                          solver="daqp", damping=1e-3, limits=limits)
      cfg.integrate_inplace(vel, 1 / FPS)
    q = cfg.q.copy()
    rows.append(np.concatenate([q[:3], q[[4, 5, 6, 3]], q[7:]]))
    com_err.append(np.linalg.norm(cfg.data.subtree_com[1][:2] - target))
    foot_err.append(max(np.linalg.norm(cfg.data.body(f"{s}_ankle_roll_link").xpos - feet[s].transform_target_to_world.translation())
                        for s in feet))
  return np.array(rows), np.array(com_err), np.array(foot_err)


def report(model, motion, com_err, foot_err):
  data = mujoco.MjData(model)
  pairs = {}
  limit_margin = np.inf
  lim = model.jnt_range[1:]
  for row in motion:
    data.qpos[:3] = row[:3]
    data.qpos[3:7] = row[[6, 3, 4, 5]]
    data.qpos[7:] = row[7:]
    mujoco.mj_forward(model, data)
    limit_margin = min(limit_margin, np.minimum(row[7:] - lim[:, 0], lim[:, 1] - row[7:]).min())
    for c in data.contact:
      names = tuple(sorted(model.body(model.geom_bodyid[g]).name for g in c.geom))
      if "world" not in names and "terrain" not in names and c.dist < -0.002:
        pairs[names] = pairs.get(names, 0) + 1
  vel = np.abs(np.diff(motion[:, 7:], axis=0)) * FPS
  return {"duration_s": round((len(motion) - 1) / FPS, 2),
          "com_err_max_m": round(float(com_err.max()), 3),
          "foot_err_max_m": round(float(foot_err.max()), 3),
          "joint_limit_margin_rad": round(float(limit_margin), 3),
          "joint_vel_max": round(float(vel.max()), 2),
          "root_z_min_m": round(float(motion[:, 2].min()), 3),
          "self_contact_frames": {" / ".join(k): v for k, v in pairs.items()}}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--xml", required=True, help="g1_23 MJCF scene")
  ap.add_argument("--out", required=True)
  ap.add_argument("--only")
  a = ap.parse_args()
  model = mujoco.MjModel.from_xml_path(a.xml)
  os.makedirs(a.out, exist_ok=True)
  summary = {}
  for name, make in CLIPS.items():
    if a.only and name != a.only:
      continue
    motion, ce, fe = solve(model, make())
    np.savetxt(os.path.join(a.out, f"{name}_g1_23.csv"), motion, delimiter=",", fmt="%.6f")
    summary[name] = report(model, motion, ce, fe)
    print(name, json.dumps(summary[name]))
  with open(os.path.join(a.out, "gen_report.json"), "w") as f:
    json.dump(summary, f, indent=2)


if __name__ == "__main__":
  main()
