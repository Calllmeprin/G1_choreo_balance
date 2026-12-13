"""Robot-to-robot retargeting by whole-body IK: G1-29 CSV -> G1-23 / R1 CSV.

Why
---
Our G1-23 and R1 clips used to be made by DROPPING joint columns from G1-29
clips ("column drop", robots/robot_config.map_csv_columns). G1-23 has no waist
roll/pitch and no wrist pitch/yaw; R1 has no waist pitch and no wrist
pitch/yaw. Dropping a waist column silently changes where the torso points
(and so where the arms and hands are), and the torso is the policy's anchor
body. This tool instead asks: which pose of the TARGET robot puts its tracked
bodies (pelvis, torso, knees, feet, shoulders, elbows, hands) where the G1-29
source put them? The legs/pelvis then absorb the missing waist pitch/roll.

How
---
1. FK of the source clip on the G1-29 model -> world pose of each key body.
2. For a smaller robot (R1) all positions are scaled by k = pelvis-to-sole
   ratio about the first frame's root xy and the floor (same k the
   Playground applies to the root in column-drop mode, so both methods aim at
   the same targets). Ankle targets keep the target robot's own sole offset.
3. Per frame, damped Gauss-Newton on the target's qpos (free root + joints),
   warm-started from the previous frame, joint ranges enforced by
   projection into the Playground's soft limits (90 % of the MJCF range,
   --limit_factor). Residuals:
   torso orientation (heavy), feet pose (heavy), pelvis/hands/elbows/knees
   position, light pelvis orientation, and a light pull toward the
   column-drop joint angles (keeps arms/legs in the source's style where the
   bodies do not pin them down).

Only numpy + mujoco are needed; runs on CPU. The MJCFs are the exact training
models exported by tools/sim2sim/export_mjcf.py (cached in runs/mjcf/).

Usage:
  python tools/retarget/robot_ik.py --robot g1_23 --in_csv clip_g1_29.csv \
      --out_csv clip_g1_23_ik.csv [--input_fps 30]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)
from robots import robot_config  # pylint: disable=wrong-import-position

import mujoco  # pylint: disable=wrong-import-position,g-import-not-at-top

SOURCE_ROBOT = "g1_29"

# (body, position weight, orientation weight). Weights are per metre / per
# radian of error. Torso orientation is THE quantity column-drop gets wrong.
# Hand body differs per robot (G1: wrist_yaw_link, R1: wrist_roll_link); it
# is resolved by hand_body() below.
KEY_BODIES = (
    ("pelvis", 1.0, 0.3),
    ("torso_link", 1.0, 3.0),
    ("left_ankle_roll_link", 4.0, 1.5),
    ("right_ankle_roll_link", 4.0, 1.5),
    ("left_knee_link", 0.5, 0.0),
    ("right_knee_link", 0.5, 0.0),
    ("left_shoulder_roll_link", 0.5, 0.0),
    ("right_shoulder_roll_link", 0.5, 0.0),
    ("left_elbow_link", 1.0, 0.0),
    ("right_elbow_link", 1.0, 0.0),
    ("HAND_L", 1.5, 0.0),
    ("HAND_R", 1.5, 0.0),
)
POSTURE_W = 0.05   # pull toward column-drop joint angles (per rad)
SMOOTH_W = 0.02    # pull toward previous frame's solution (per rad)
ARM_POSTURE_W = 1.0  # arms copied by angle when arm geometry differs (R1)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def mjcf_path(robot: str, mjcf_root: str | None = None) -> str:
  """Exact training MJCF for `robot`; exported (CPU, seconds) if missing."""
  root = mjcf_root or os.environ.get("RETARGET_MJCF_DIR") or os.path.join(REPO, "runs", "mjcf")
  xml = os.path.join(root, f"{robot}_mjcf", f"{robot}_scene.xml")
  if os.path.exists(xml):
    return xml
  # export_mjcf imports the Playground, which reads G1_VARIANT at import.
  # The parent may already carry the TARGET robot's variant: strip it and let
  # export_mjcf set the right one.
  env = {k: v for k, v in os.environ.items() if k != "G1_VARIANT"}
  env.setdefault("CUDA_VISIBLE_DEVICES", "")
  env.setdefault("JAX_PLATFORMS", "cpu")
  cmd = [sys.executable, os.path.join(REPO, "tools", "sim2sim", "export_mjcf.py"),
         "--robot", robot, "--out_dir", os.path.dirname(xml)]
  print(f"[robot_ik] exporting MJCF for {robot}: {' '.join(cmd)}", file=sys.stderr)
  subprocess.run(cmd, check=True, env=env, cwd=REPO)
  return xml


def hand_body(model: mujoco.MjModel, side: str) -> str:
  """Last link of the arm chain that exists (wrist_yaw on G1, wrist_roll on R1)."""
  for n in (f"{side}_wrist_yaw_link", f"{side}_wrist_roll_link"):
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) >= 0:
      # On G1-23 wrist_yaw_link still exists (welded): fine, same place.
      return n
  raise KeyError(f"no hand body for {side}")


def resolve_body(model, name: str) -> str:
  return {"HAND_L": hand_body(model, "left"), "HAND_R": hand_body(model, "right")}.get(name, name)


def joint_qadr(model, names: list[str]) -> np.ndarray:
  return np.array([model.jnt_qposadr[model.joint(n).id] for n in names])


def sole_offset(model) -> dict[str, float]:
  """Ankle-roll-link height above the lowest foot collision point, zero pose.

  Lowest point of each foot geom (box or sphere, in world, at qpos0 with the
  root lifted so nothing is below zero) relative to the ankle link origin.
  """
  d = mujoco.MjData(model)
  d.qpos[:] = model.qpos0
  d.qpos[2] = 2.0
  mujoco.mj_kinematics(model, d)
  out = {}
  for side in ("left", "right"):
    b = model.body(f"{side}_ankle_roll_link").id
    zs = []
    for g in range(model.ngeom):
      if model.geom_bodyid[g] != b or model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
        continue
      t, s, R = model.geom_type[g], model.geom_size[g], d.geom_xmat[g].reshape(3, 3)
      c = d.geom_xpos[g]
      if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        zs.append(c[2] - s[0])
      elif t == mujoco.mjtGeom.mjGEOM_BOX:
        zs.append(c[2] - np.abs(R[2, :]) @ s[:3])
      elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        zs.append(c[2] - abs(R[2, 2]) * s[1] - s[0])
    if not zs:
      raise ValueError(f"no foot collision geoms on {side}_ankle_roll_link")
    out[side] = float(d.xpos[b][2] - min(zs))
  return out


def pelvis_to_sole(model) -> float:
  d = mujoco.MjData(model)
  d.qpos[:] = model.qpos0
  d.qpos[2] = 2.0
  mujoco.mj_kinematics(model, d)
  so = sole_offset(model)
  ank = d.xpos[model.body("left_ankle_roll_link").id][2] - so["left"]
  return float(d.xpos[model.body("pelvis").id][2] - ank)


# ---------------------------------------------------------------------------
# CSV <-> qpos
# ---------------------------------------------------------------------------
def csv_to_qpos(motion: np.ndarray, model, joint_names: list[str]) -> np.ndarray:
  """CSV rows (pos3, quat xyzw, joints in joint_names order) -> model qpos."""
  q = np.tile(model.qpos0, (len(motion), 1))
  q[:, 0:3] = motion[:, 0:3]
  q[:, 3] = motion[:, 6]          # w
  q[:, 4:7] = motion[:, 3:6]      # xyz
  q[:, joint_qadr(model, joint_names)] = motion[:, 7:7 + len(joint_names)]
  return q


def qpos_to_csv(q: np.ndarray, model, joint_names: list[str]) -> np.ndarray:
  out = np.zeros((len(q), 7 + len(joint_names)))
  out[:, 0:3] = q[:, 0:3]
  out[:, 3:6] = q[:, 4:7]
  out[:, 6] = q[:, 3]
  out[:, 7:] = q[:, joint_qadr(model, joint_names)]
  return out


def fk_bodies(model, qpos: np.ndarray, bodies: list[str]):
  """World positions [T,B,3] and rotation matrices [T,B,3,3] of `bodies`."""
  d = mujoco.MjData(model)
  ids = [model.body(b).id for b in bodies]
  P = np.zeros((len(qpos), len(ids), 3))
  R = np.zeros((len(qpos), len(ids), 3, 3))
  for t, q in enumerate(qpos):
    d.qpos[:] = q
    mujoco.mj_kinematics(model, d)
    P[t] = d.xpos[ids]
    R[t] = d.xmat[ids].reshape(-1, 3, 3)
  return P, R


def rot_log(R: np.ndarray) -> np.ndarray:
  """so(3) log of a rotation matrix (axis * angle), robust near 0 and pi."""
  c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
  ang = np.arccos(c)
  v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
  if ang < 1e-6:
    return 0.5 * v
  if np.pi - ang < 1e-4:  # near pi: use the diagonal
    ax = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
    ax *= np.sign(v + 1e-12) if np.any(np.abs(v) > 1e-9) else 1.0
    return ax / (np.linalg.norm(ax) + 1e-12) * ang
  return v * (ang / (2.0 * np.sin(ang)))


def rot_exp(w: np.ndarray) -> np.ndarray:
  """Rotation matrix from an axis*angle vector (Rodrigues)."""
  a = np.linalg.norm(w)
  if a < 1e-12:
    return np.eye(3)
  k = w / a
  K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
  return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def rot_angle(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
  """Angle (rad) between rotation stacks [...,3,3]."""
  tr = np.einsum("...ij,...ij->...", Ra, Rb)  # trace(Ra^T Rb)
  return np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))


# ---------------------------------------------------------------------------
# Column-drop baseline (what the pipeline does today) and targets
# ---------------------------------------------------------------------------
def column_drop_qpos(src_motion: np.ndarray, tgt_model, tgt_cfg, root_scale: float) -> np.ndarray:
  """Exactly what training gets in drop mode: joints by name, root scaled by k
  about the first frame (the Playground's CSV_ROOT_SCALE for R1)."""
  mapped = robot_config.map_csv_columns(src_motion, tgt_cfg)
  m = mapped.copy()
  k = root_scale
  m[:, :2] = m[0, :2] + k * (m[:, :2] - m[0, :2])
  m[:, 2] *= k
  return csv_to_qpos(m, tgt_model, tgt_cfg.joint_names)


def scaled_targets(P_src, R_src, bodies, k, origin_xy, so_src, so_tgt):
  """Scale source body positions into the target robot's size.

  x/y about the first frame's root, z about the floor. Ankle z keeps the
  target's own sole offset (so soles land where the source soles were).
  """
  P = P_src.copy()
  P[..., :2] = origin_xy + k * (P[..., :2] - origin_xy)
  P[..., 2] *= k
  for i, b in enumerate(bodies):
    for side in ("left", "right"):
      if b == f"{side}_ankle_roll_link":
        P[:, i, 2] = k * (P_src[:, i, 2] - so_src[side]) + so_tgt[side]
  return P, R_src


ARM_BODIES = ("shoulder_roll_link", "elbow_link", "HAND")


def arm_geometry(model) -> dict:
  """Per side: shoulder anchor (shoulder_pitch_link origin, fixed in the torso
  frame) and arm length (anchor->elbow->hand) at the zero pose."""
  d = mujoco.MjData(model)
  d.qpos[:] = model.qpos0
  mujoco.mj_kinematics(model, d)
  tid = model.body("torso_link").id
  Rt, pt = d.xmat[tid].reshape(3, 3), d.xpos[tid]
  out = {}
  for side in ("left", "right"):
    a = d.xpos[model.body(f"{side}_shoulder_pitch_link").id]
    e = d.xpos[model.body(f"{side}_elbow_link").id]
    h = d.xpos[model.body(hand_body(model, side)).id]
    out[side] = dict(anchor_t=Rt.T @ (a - pt),
                     length=float(np.linalg.norm(e - a) + np.linalg.norm(h - e)))
  return out


def same_arms(ms, mt, tol: float = 2e-3) -> bool:
  """True when both robots' arms have the same anchor and length (G1-23)."""
  a, b = arm_geometry(ms), arm_geometry(mt)
  return all(np.linalg.norm(a[s]["anchor_t"] - b[s]["anchor_t"]) < tol
             and abs(a[s]["length"] - b[s]["length"]) < tol for s in a)


def arm_targets(P_t, tb, ms, mt, q_src, sb):
  """Arm bodies relative to the TARGET's own shoulder, scaled by arm length.

  Absolute hand positions are wrong when shoulders sit at different widths
  (R1's are not G1's): the IK would then adduct the shoulder into its limit.
  Instead: target = own shoulder anchor + (arm ratio) * (source body - source
  anchor), all in world with the source torso orientation (= torso target).
  """
  ga, gb = arm_geometry(ms), arm_geometry(mt)
  ti = tb.index("torso_link")
  names = ["torso_link"] + [f"{s}_shoulder_pitch_link" for s in ("left", "right")]
  Pa, Ra = fk_bodies(ms, q_src, names)
  P = P_t.copy()
  for side in ("left", "right"):
    ratio = gb[side]["length"] / ga[side]["length"]
    anc_s = Pa[:, 1 if side == "left" else 2]                             # [T,3]
    anc_t = P_t[:, ti] + np.einsum("tij,j->ti", Ra[:, 0], gb[side]["anchor_t"])
    for b in ARM_BODIES:
      name = hand_body(mt, side) if b == "HAND" else f"{side}_{b}"
      i = tb.index(name)
      src_name = sb[i]
      j = sb.index(src_name)
      Psrc = fk_bodies(ms, q_src, [src_name])[0][:, 0]
      P[:, j] = anc_t + ratio * (Psrc - anc_s)
  return P


# ---------------------------------------------------------------------------
# IK
# ---------------------------------------------------------------------------
class FrameIK:
  """Damped Gauss-Newton on qpos for one frame (reused across frames)."""

  def __init__(self, model, bodies: list[str], wpos, wrot, joint_names, wpost,
               limit_factor: float = 0.9, iters: int = 12, damping: float = 1e-3):
    self.m = model
    self.d = mujoco.MjData(model)
    self.ids = [model.body(b).id for b in bodies]
    self.wpos = np.asarray(wpos, float)
    self.wrot = np.asarray(wrot, float)
    self.iters = iters
    self.wpost = np.asarray(wpost, float)  # per joint posture weight
    self.damping = damping
    self.jadr = joint_qadr(model, joint_names)
    self.jdof = np.array([model.jnt_dofadr[model.joint(n).id] for n in joint_names])
    jid = [model.joint(n).id for n in joint_names]
    lo, hi = model.jnt_range[jid, 0].copy(), model.jnt_range[jid, 1].copy()
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    half = half * limit_factor  # 0.9 = the Playground's soft joint limits
    self.lo, self.hi = mid - half, mid + half
    self.jacp = np.zeros((3, model.nv))
    self.jacr = np.zeros((3, model.nv))

  def solve(self, q0, P_t, R_t, q_post, q_prev):
    m, d = self.m, self.d
    q = q0.copy()
    nv = m.nv
    for _ in range(self.iters):
      d.qpos[:] = q
      mujoco.mj_kinematics(m, d)
      mujoco.mj_comPos(m, d)
      rows, res = [], []
      for i, b in enumerate(self.ids):
        if self.wpos[i] > 0:
          mujoco.mj_jacBody(m, d, self.jacp, None, b)
          rows.append(self.wpos[i] * self.jacp.copy())
          res.append(self.wpos[i] * (P_t[i] - d.xpos[b]))
        if self.wrot[i] > 0:
          mujoco.mj_jacBody(m, d, None, self.jacr, b)
          Rc = d.xmat[b].reshape(3, 3)
          rows.append(self.wrot[i] * self.jacr.copy())
          res.append(self.wrot[i] * rot_log(R_t[i] @ Rc.T))
      # Joint-space regularisers (posture toward column-drop, smoothness).
      Jj = np.zeros((len(self.jdof), nv))
      Jj[np.arange(len(self.jdof)), self.jdof] = 1.0
      rows.append(self.wpost[:, None] * Jj)
      res.append(self.wpost * (q_post[self.jadr] - q[self.jadr]))
      if q_prev is not None:
        rows.append(SMOOTH_W * Jj)
        res.append(SMOOTH_W * (q_prev[self.jadr] - q[self.jadr]))
      J = np.vstack(rows)
      r = np.concatenate(res)
      H = J.T @ J + self.damping * np.eye(nv)
      dq = np.linalg.solve(H, J.T @ r)
      mujoco.mj_integratePos(m, q, dq, 1.0)
      q[self.jadr] = np.clip(q[self.jadr], self.lo, self.hi)
      q[3:7] /= np.linalg.norm(q[3:7])
      if np.linalg.norm(dq) < 1e-5:
        break
    return q


def retarget(src_motion: np.ndarray, robot: str, mjcf_root: str | None = None,
             limit_factor: float = 0.9, iters: int = 12, verbose: bool = True,
             torso_blend: float = 1.0):
  """G1-29 CSV rows -> (target CSV rows, info dict)."""
  src_cfg = robot_config.load(SOURCE_ROBOT)
  tgt_cfg = robot_config.load(robot)
  ms = mujoco.MjModel.from_xml_path(mjcf_path(SOURCE_ROBOT, mjcf_root))
  mt = mujoco.MjModel.from_xml_path(mjcf_path(robot, mjcf_root))
  if src_motion.shape[1] != src_cfg.csv_num_cols:
    raise ValueError(f"source must be a {src_cfg.csv_num_cols}-column G1-29 CSV,"
                     f" got {src_motion.shape[1]}")
  k = tgt_cfg.csv_root_scale
  tb = [resolve_body(mt, b) for b, _, _ in KEY_BODIES]
  sb = [resolve_body(ms, b) if b not in ("HAND_L", "HAND_R") else None for b, _, _ in KEY_BODIES]
  # Hands: compare the SAME physical link. R1's last arm link is wrist_roll,
  # so use G1-29's wrist_roll for R1 and wrist_yaw for G1-23.
  sb = [t if s is None else s for s, t in zip(sb, tb)]
  q_src = csv_to_qpos(src_motion, ms, src_cfg.joint_names)
  P_src, R_src = fk_bodies(ms, q_src, sb)
  so_s, so_t = sole_offset(ms), sole_offset(mt)
  P_t, R_t = scaled_targets(P_src, R_src, tb, k, src_motion[0, :2], so_s, so_t)
  q_drop = column_drop_qpos(src_motion, mt, tgt_cfg, k)
  if torso_blend < 1.0:
    # Partial transfer: torso target part-way from the column-drop torso to
    # the source torso. 1 = full (the pelvis takes all of the missing waist
    # pitch/roll, up to ~30 deg extra pelvis tilt); 0 = drop's torso, but
    # feet/hands still fixed by IK.
    ti = tb.index("torso_link")
    Rd = fk_bodies(mt, q_drop, ["torso_link"])[1][:, 0]
    R_t = R_t.copy()
    for t in range(len(R_t)):
      R_t[t, ti] = Rd[t] @ rot_exp(torso_blend * rot_log(Rd[t].T @ R_t[t, ti]))
  wpos = [w for _, w, _ in KEY_BODIES]
  wpost = np.full(tgt_cfg.nj, POSTURE_W)
  if not same_arms(ms, mt):
    # Different arm geometry (R1): hand/elbow positions are not a fair target
    # (shoulder width, link offsets differ; matching them parks the shoulder
    # roll on its limit). The arm pose RELATIVE TO THE TORSO is what the
    # source means, and the arm joint angles encode exactly that, so copy
    # them (strong posture) and let the IK fix the torso they hang from.
    for i, (b, _, _) in enumerate(KEY_BODIES):
      if any(x in b for x in ("shoulder", "elbow", "HAND")):
        wpos[i] = 0.0
    for i, n in enumerate(tgt_cfg.joint_names):
      if any(x in n for x in ("shoulder", "elbow", "wrist")):
        wpost[i] = ARM_POSTURE_W
  ik = FrameIK(mt, tb, wpos, [w for _, _, w in KEY_BODIES],
               tgt_cfg.joint_names, wpost, limit_factor=limit_factor, iters=iters)
  out = np.zeros_like(q_drop)
  q = q_drop[0].copy()
  q[ik.jadr] = np.clip(q[ik.jadr], ik.lo, ik.hi)
  t0 = time.time()
  for t in range(len(q_drop)):
    # First frame: more iterations from the column-drop pose.
    if t == 0:
      ik.iters, it0 = iters * 5, iters
    q = ik.solve(q, P_t[t], R_t[t], q_drop[t], out[t - 1] if t else None)
    if t == 0:
      ik.iters = it0
    out[t] = q
    if verbose and t and t % 1000 == 0:
      print(f"[robot_ik] {robot}: frame {t}/{len(q_drop)} ({time.time() - t0:.0f}s)", file=sys.stderr)
  info = dict(robot=robot, frames=len(out), root_scale=k, seconds=time.time() - t0,
              sole_offset_src=so_s, sole_offset_tgt=so_t, limit_factor=limit_factor, torso_blend=torso_blend)
  return qpos_to_csv(out, mt, tgt_cfg.joint_names), info


def main(argv=None) -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--robot", required=True, help="target robots/<name>.yaml (g1_23, r1, r1_26)")
  p.add_argument("--in_csv", required=True, help="G1-29 CSV (36 columns, no header)")
  p.add_argument("--out_csv", required=True)
  p.add_argument("--mjcf_root", default=None, help="default runs/mjcf (or $RETARGET_MJCF_DIR)")
  p.add_argument("--limit_factor", type=float, default=0.9,
                 help="IK keeps joints inside this fraction of the MJCF range"
                      " (0.9 = Playground soft limits; 1.0 = hard range)")
  p.add_argument("--iters", type=int, default=12)
  p.add_argument("--torso_blend", type=float,
                 default=float(os.environ.get("RETARGET_TORSO_BLEND", 1.0)),
                 help="1 = match the source torso fully (pelvis tilts more);"
                      " 0.5 = half way between column-drop and source torso"
                      " (env RETARGET_TORSO_BLEND)")
  a = p.parse_args(argv)
  src = np.loadtxt(a.in_csv, delimiter=",", ndmin=2)
  out, info = retarget(src, a.robot, a.mjcf_root, a.limit_factor, a.iters,
                       torso_blend=a.torso_blend)
  os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
  np.savetxt(a.out_csv, out, delimiter=",", fmt="%.6f")
  print(f"[robot_ik] wrote {a.out_csv}: {info['frames']} frames, {out.shape[1]} columns,"
        f" root_scale {info['root_scale']:.4f}, {info['seconds']:.1f}s", file=sys.stderr)
  return 0


if __name__ == "__main__":
  sys.exit(main())
