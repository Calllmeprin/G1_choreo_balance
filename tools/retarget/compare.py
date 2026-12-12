"""Compare column-drop vs IK retarget of a G1-29 clip on G1-23 / R1.

Both are measured against the G1-29 source (FK on the G1-29 model, positions
scaled to the target's size exactly as robot_ik.scaled_targets does; arm
bodies relative to the target's own shoulder, robot_ik.arm_targets):

  torso_deg      torso_link orientation error (the policy's anchor body)
  body_m         mean position error over the 14 tracked bodies (task.py)
  ee_m           mean position error of feet + hands
  com_cm         horizontal whole-body CoM error (balance-relevant)
  hand_m         mean hand position error (both hands)
  skate_cms      foot horizontal speed while the SOURCE foot is planted
                 (source sole < 3 cm above its clip floor and source foot
                 speed < 15 cm/s); compare with src_skate_cms (the source's own)
  sole_mm        |target sole height - source sole height| while planted
  lim_frac       fraction of frames with any joint outside its MJCF range
  lim_soft_frac  same with the Playground's soft limits (90 % of range)
  at_soft_limit  frames with a joint parked on the soft limit (IK clamps there)
  jvel_*_rads    joint speed (smoothness; IK must not add jitter)
  lim_max_deg    worst excursion past the hard range

Usage:
  python tools/retarget/compare.py --robot g1_23 --src clip.csv --ik clip_ik.csv \
      [--fps 30] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_ik as rk  # pylint: disable=wrong-import-position
import mujoco  # pylint: disable=wrong-import-position,g-import-not-at-top

from robots import robot_config  # pylint: disable=wrong-import-position,g-import-not-at-top

TRACKED = ("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
           "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
           "left_shoulder_roll_link", "left_elbow_link", "HAND_L",
           "right_shoulder_roll_link", "right_elbow_link", "HAND_R")
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


def com_xy(model, qpos):
  """Whole-body centre of mass, horizontal [T,2] (what balance cares about)."""
  d = mujoco.MjData(model)
  out = np.zeros((len(qpos), 2))
  for t, q in enumerate(qpos):
    d.qpos[:] = q
    mujoco.mj_kinematics(model, d)
    mujoco.mj_comPos(model, d)
    out[t] = d.subtree_com[1][:2]  # body 1 = pelvis = whole robot
  return out


def _metrics(P, R, Pref, Rref, bodies, qpos, model, jnames, fps, planted, sole_src, com_ref=None):
  ti = bodies.index("torso_link")
  torso = np.degrees(rk.rot_angle(R[:, ti], Rref[:, ti]))
  err = np.linalg.norm(P - Pref, axis=-1)  # [T,B]
  ee = [bodies.index(b) for b in (*FEET, bodies[10], bodies[13])]
  out = dict(
      torso_deg_mean=float(torso.mean()), torso_deg_p95=float(np.percentile(torso, 95)),
      torso_deg_max=float(torso.max()),
      body_m_mean=float(err.mean()), body_m_p95=float(np.percentile(err.mean(1), 95)),
      ee_m_mean=float(err[:, ee].mean()),
      hand_m_mean=float(err[:, [10, 13]].mean()),
      hand_m_p95=float(np.percentile(err[:, [10, 13]].mean(1), 95)),
  )
  if com_ref is not None:
    ce = np.linalg.norm(com_xy(model, qpos) - com_ref, axis=-1)
    out["com_cm_mean"] = float(ce.mean() * 100)
    out["com_cm_p95"] = float(np.percentile(ce, 95) * 100)
  so = rk.sole_offset(model)
  skate, sole = [], []
  for j, side in enumerate(("left", "right")):
    fi = bodies.index(FEET[j])
    v = np.linalg.norm(np.diff(P[:, fi, :2], axis=0), axis=-1) * fps  # m/s
    pl = planted[1:, j]
    if pl.any():
      skate.append(v[pl])
      sole.append(np.abs((P[:, fi, 2] - so[side]) - sole_src[:, j])[planted[:, j]])
  out["skate_cms"] = float(np.concatenate(skate).mean() * 100) if skate else 0.0
  out["sole_mm"] = float(np.concatenate(sole).mean() * 1000) if sole else 0.0
  jid = [model.joint(n).id for n in jnames]
  lo, hi = model.jnt_range[jid, 0], model.jnt_range[jid, 1]
  qj = qpos[:, rk.joint_qadr(model, jnames)]
  over = np.maximum(qj - hi, 0) + np.maximum(lo - qj, 0)
  mid, half = (lo + hi) / 2, (hi - lo) / 2 * 0.9
  soft = (qj > mid + half + 1e-4) | (qj < mid - half - 1e-4)
  out["lim_frac"] = float((over > 1e-6).any(1).mean())
  out["lim_soft_frac"] = float(soft.any(1).mean())
  pin = (np.abs(qj - (mid + half)) < 0.01) | (np.abs(qj - (mid - half)) < 0.01)
  out["at_soft_limit_frac"] = float(pin.any(1).mean())
  pj = pin.mean(0)
  out["at_soft_limit_joint"] = jnames[int(np.argmax(pj))] if pj.max() > 0 else ""
  out["lim_max_deg"] = float(np.degrees(over.max()))
  jv = np.abs(np.diff(qj, axis=0)) * fps
  out["jvel_p99_rads"] = float(np.percentile(jv.max(1), 99))
  out["jvel_max_rads"] = float(jv.max())
  worst = int(np.argmax(over.max(0)))
  out["lim_worst_joint"] = jnames[worst] if over.max() > 1e-6 else ""
  return out, torso


def compare(robot: str, src_csv: str, ik_csv: str, fps: float = 30.0, mjcf_root=None):
  src = np.loadtxt(src_csv, delimiter=",", ndmin=2)
  ikm = np.loadtxt(ik_csv, delimiter=",", ndmin=2)
  scfg, tcfg = robot_config.load(rk.SOURCE_ROBOT), robot_config.load(robot)
  ms = mujoco.MjModel.from_xml_path(rk.mjcf_path(rk.SOURCE_ROBOT, mjcf_root))
  mt = mujoco.MjModel.from_xml_path(rk.mjcf_path(robot, mjcf_root))
  k = tcfg.csv_root_scale
  tb = [rk.resolve_body(mt, b) for b in TRACKED]
  sb = [rk.resolve_body(ms, b) if not b.startswith("HAND") else t for b, t in zip(TRACKED, tb)]
  q_src = rk.csv_to_qpos(src, ms, scfg.joint_names)
  Ps, Rs = rk.fk_bodies(ms, q_src, sb)
  so_s, so_t = rk.sole_offset(ms), rk.sole_offset(mt)
  Pref, Rref = rk.scaled_targets(Ps, Rs, tb, k, src[0, :2], so_s, so_t)
  Pref = rk.arm_targets(Pref, tb, ms, mt, q_src, sb)  # arms relative to own shoulder
  # Planted = source foot near ITS clip floor (min sole height) and slow.
  fi = [sb.index(f) for f in FEET]
  sole_src = np.stack([k * (Ps[:, fi[j], 2] - so_s[s]) for j, s in enumerate(("left", "right"))], 1)
  floor = np.percentile(sole_src, 1, axis=0)
  vs = np.zeros_like(sole_src)
  vs[1:] = np.stack([np.linalg.norm(np.diff(Pref[:, fi[j], :2], axis=0), axis=-1) * fps for j in range(2)], 1)
  planted = (sole_src - floor < 0.03) & (vs < 0.15)

  com_ref = com_xy(ms, q_src)
  com_ref = src[0, :2] + k * (com_ref - src[0, :2])
  vsrc = vs[1:][planted[1:]]
  res = {"src_skate_cms": float(vsrc.mean() * 100) if vsrc.size else 0.0}
  res |= {"robot": robot, "clip": os.path.basename(src_csv), "frames": len(src),
         "planted_frac": planted.mean(0).tolist()}
  series = {}
  for name, q in (("drop", rk.column_drop_qpos(src, mt, tcfg, k)),
                  ("ik", rk.csv_to_qpos(ikm, mt, tcfg.joint_names))):
    P, R = rk.fk_bodies(mt, q, tb)
    res[name], series[name] = _metrics(P, R, Pref, Rref, tb, q, mt, tcfg.joint_names, fps, planted, sole_src, com_ref)
  # Worst 2-s windows of column-drop torso error: where the waist matters.
  w = int(2 * fps)
  if len(src) > w:
    c = np.convolve(series["drop"], np.ones(w) / w, mode="valid")
    top = []
    for i in np.argsort(-c):
      if all(abs(i - j) >= w for j in top):
        top.append(int(i))
      if len(top) == 3:
        break
    res["drop_worst_windows"] = [{"t_s": round(i / fps, 1), "torso_deg": round(float(c[i]), 1)} for i in top]
  res["drop_torso_deg_over10_frac"] = float((series["drop"] > 10).mean())
  return res


def main(argv=None) -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--robot", required=True)
  p.add_argument("--src", required=True)
  p.add_argument("--ik", required=True)
  p.add_argument("--fps", type=float, default=30.0)
  p.add_argument("--json", default=None)
  a = p.parse_args(argv)
  r = compare(a.robot, a.src, a.ik, a.fps)
  print(json.dumps(r, indent=1))
  if a.json:
    with open(a.json, "w") as f:
      json.dump(r, f, indent=1)
  return 0


if __name__ == "__main__":
  sys.exit(main())
