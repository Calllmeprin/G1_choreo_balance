"""Check a REFERENCE motion (ref.npz) before training: does the motion itself
make the robot hit itself or go past its joint limits?

No policy involved: every frame is posed kinematically in the training model
and MuJoCo's collision detection lists penetrating geom pairs. Run it on every
new clip (keyframe, blend, retarget). If the reference already collides, the
policy will either collide on the robot or have to leave the dance.

  .venv-tools/bin/python tools/safety/check_motion.py --robot g1_23 \\
      --train_xml runs/mjcf/g1_23_mjcf/g1_23_scene.xml --motion runs/x/ref.npz

Exit 0 = clean, 1 = collisions / limits above the allowed amount, 2 = bad input.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import mujoco
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def check_motion(train_xml: str, prof: dict, motion: dict, min_depth_m: float = 0.005,
                 limit_tol: float = 0.01) -> dict:
  """Per-frame self-collision and joint-limit check of a reference clip."""
  joints = prof["joints"]
  m = mujoco.MjModel.from_xml_path(train_xml)
  d = mujoco.MjData(m)
  qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in joints])
  free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
  rq = int(m.jnt_qposadr[free])
  lim = np.array(prof["limits"], float)
  bp, bq, jp = motion["body_pos_w"], motion["body_quat_w"], motion["joint_pos"]
  nj = min(len(joints), jp.shape[1])
  static = {g for g in range(m.ngeom) if m.body_weldid[m.geom_bodyid[g]] == 0}
  pairs, frames, over = Counter(), [], {}
  for t in range(len(jp)):
    d.qpos[:] = m.qpos0
    d.qpos[rq:rq + 3] = bp[t, 0]
    d.qpos[rq + 3:rq + 7] = bq[t, 0]
    d.qpos[qadr[:nj]] = jp[t, :nj]
    mujoco.mj_forward(m, d)
    hit = False
    for i in range(d.ncon):
      g1, g2 = d.contact.geom1[i], d.contact.geom2[i]
      if g1 in static or g2 in static or d.contact.dist[i] > -min_depth_m:
        continue
      pairs[tuple(sorted((m.body(m.geom_bodyid[g1]).name,
                          m.body(m.geom_bodyid[g2]).name)))] += 1
      hit = True
    if hit:
      frames.append(t)
    ex = np.maximum(lim[:nj, 0] - jp[t, :nj], jp[t, :nj] - lim[:nj, 1])
    for k in np.where(ex > limit_tol)[0]:
      over[joints[k]] = max(over.get(joints[k], 0.0), float(ex[k]))
  fps = float(np.asarray(motion.get("fps", [50.0])).reshape(-1)[0])
  segs = []
  if frames:
    start = frames[0]
    for a, b in zip(frames, frames[1:] + [None]):
      if b is None or b != a + 1:
        segs.append((start / fps, a / fps))
        start = b
    segs.sort(key=lambda s: s[0] - s[1])
  return {"frames": len(jp), "fps": fps, "collision_frames": len(frames),
          "collision_frac": len(frames) / max(1, len(jp)),
          "pairs": pairs.most_common(), "segments_s": segs, "past_limit_rad": over}


def main(argv=None) -> int:
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--robot", help="profile name in robots/profiles")
  p.add_argument("--profile", help="path to a robot profile YAML")
  p.add_argument("--train_xml", required=True)
  p.add_argument("--motion", required=True)
  p.add_argument("--min_depth_m", type=float, default=0.005,
                 help="penetration deeper than this counts as a collision")
  p.add_argument("--limit_tol", type=float, default=0.01)
  p.add_argument("--max_collision_frac", type=float, default=0.0,
                 help="allowed fraction of frames with a self-collision")
  args = p.parse_args(argv)
  path = args.profile or os.path.join(REPO, "robots", "profiles", f"{args.robot}.yaml")
  if not os.path.exists(path):
    print(f"profile not found: {path}")
    return 2
  with open(path, encoding="utf-8") as f:
    prof = yaml.safe_load(f)
  r = check_motion(args.train_xml, prof, dict(np.load(args.motion)),
                   args.min_depth_m, args.limit_tol)
  print(f"{prof.get('name', '?')}: {r['frames']} frames ({r['frames'] / r['fps']:.1f} s)")
  print(f"self-collision in {r['collision_frames']} frames ({r['collision_frac']:.1%})")
  for (b1, b2), n in r["pairs"][:6]:
    print(f"  {b1} ~ {b2}: {n} frames")
  if r["segments_s"]:
    print("  longest segments (s): " + ", ".join(
        f"{a:.1f}-{b:.1f}" for a, b in r["segments_s"][:5]))
  over = r["past_limit_rad"]
  print("joint angles past the limit: " + (
      ", ".join(f"{k} {v:.3f} rad" for k, v in over.items()) if over else "none"))
  ok = r["collision_frac"] <= args.max_collision_frac and not over
  print(f"\nMOTION CHECK: {'PASS' if ok else 'FAIL'}")
  if not ok:
    print("Fix: widen the arms (shoulder roll) in those segments, re-retarget, "
          "or pick another clip.")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
