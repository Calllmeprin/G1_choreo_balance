"""Stick-figure stills: G1-29 source vs column-drop vs IK (CPU only, matplotlib).

  python tools/retarget/snapshot.py --robot g1_23 --src clip.csv \
      --ik clip_ik.csv --times 14.0,87.7 --out shots.png

Each row is one time; columns are side view (torso pitch) and front view
(torso roll), in the source pelvis's heading frame. Black = source (scaled to
the target's size), red = column-drop, blue = IK.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_ik as rk  # noqa: E402
import mujoco  # noqa: E402
from robots import robot_config  # noqa: E402

CHAINS = (("left_ankle_roll_link", "left_knee_link", "left_hip_roll_link", "pelvis"),
          ("right_ankle_roll_link", "right_knee_link", "right_hip_roll_link", "pelvis"),
          ("pelvis", "torso_link", "HEAD"),
          ("HAND_L", "left_elbow_link", "left_shoulder_roll_link", "torso_link"),
          ("HAND_R", "right_elbow_link", "right_shoulder_roll_link", "torso_link"))


def points(model, q):
  """name -> world position; HEAD = 0.45 m up the torso z axis."""
  d = mujoco.MjData(model)
  d.qpos[:] = q
  mujoco.mj_kinematics(model, d)
  out = {}
  for ch in CHAINS:
    for b in ch:
      if b == "HEAD":
        t = model.body("torso_link").id
        out[b] = d.xpos[t] + d.xmat[t].reshape(3, 3)[:, 2] * 0.45
      else:
        out[b] = d.xpos[model.body(rk.resolve_body(model, b)).id].copy()
  return out


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--robot", required=True)
  p.add_argument("--src", required=True)
  p.add_argument("--ik", required=True)
  p.add_argument("--times", required=True)
  p.add_argument("--fps", type=float, default=30)
  p.add_argument("--out", required=True)
  a = p.parse_args()
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  sc, tc = robot_config.load("g1_29"), robot_config.load(a.robot)
  ms = mujoco.MjModel.from_xml_path(rk.mjcf_path("g1_29"))
  mt = mujoco.MjModel.from_xml_path(rk.mjcf_path(a.robot))
  src = np.loadtxt(a.src, delimiter=",", ndmin=2)
  k = tc.csv_root_scale
  qs = rk.csv_to_qpos(src, ms, sc.joint_names)
  qd = rk.column_drop_qpos(src, mt, tc, k)
  qi = rk.csv_to_qpos(np.loadtxt(a.ik, delimiter=",", ndmin=2), mt, tc.joint_names)
  times = [float(x) for x in a.times.split(",")]
  fig, axs = plt.subplots(len(times), 2, figsize=(8, 4.2 * len(times)), squeeze=False)
  for r, t in enumerate(times):
    i = min(int(round(t * a.fps)), len(src) - 1)
    ps = points(ms, qs[i])
    o = ps["pelvis"].copy()
    o[2] = 0
    # Heading frame of the source pelvis (yaw only).
    R = np.array(src[i, 3:7])
    x, y, z, w = R
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = np.cos(yaw), np.sin(yaw)
    H = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])  # world -> heading
    for col, (ax_i, lab) in enumerate(((0, "side (x fwd)"), (1, "front (y left)"))):
      ax = axs[r, col]
      for pts, color, name in ((ps, "k", "source"), (points(mt, qd[i]), "tab:red", "drop"),
                               (points(mt, qi[i]), "tab:blue", "IK")):
        for ch in CHAINS:
          # Target clips live in the scaled world (root xy about frame 0).
          ot = o.copy()
          ot[:2] = src[0, :2] + k * (o[:2] - src[0, :2])
          P = np.array([H @ ((pts[b] - o) * k if pts is ps else (pts[b] - ot)) for b in ch])
          ax.plot(P[:, ax_i], P[:, 2], "-o", color=color, ms=2.5, lw=1.6, alpha=0.8,
                  label=name if ch is CHAINS[0] else None)
      ax.axhline(0, color="0.6", lw=0.8)
      ax.set_aspect("equal")
      ax.set_xlim(-0.8, 0.8)
      ax.set_ylim(-0.05, 1.45)
      ax.set_title(f"{a.robot}  t={t:.1f}s  {lab}", fontsize=9)
      if r == 0 and col == 0:
        ax.legend(fontsize=8, loc="upper left")
  fig.tight_layout()
  fig.savefig(a.out, dpi=110)
  print("wrote", a.out)


if __name__ == "__main__":
  main()
