"""Edit reference clips (ref.npz): slice, chain with blends, time-scale, lint.

A clip is the dict stored in ref.npz (50 fps, robot-specific, the format the
trainer and tools/safety_check.py read):
  joint_pos, joint_vel [T, nj] · body_pos_w [T, B, 3] · body_quat_w [T, B, 4]
  (wxyz) · body_lin_vel_w, body_ang_vel_w [T, B, 3] · fps [1]
Body index 0 is the pelvis (the free joint's body).

Everything here goes through ONE path, `assemble()`: pelvis pose + joint angles
-> forward kinematics of the training MJCF for all bodies -> velocities by
central differences (np.gradient, which is exactly how the clips we received
were made: their joint_vel equals np.gradient(joint_pos) to 0.0 and their body
poses equal our FK to 0.0). So an edited clip has the same conventions as the
source, and "identity" edits (no blend, no speed change) reproduce the input.

What the edits do
  slice_clip     frames [t0, t1) in seconds.
  chain          clips one after another. With blend_s > 0 each next clip is
                 rigidly moved (yaw about z + translation in xy) so its first
                 pelvis pose sits where the previous clip ended, and
                 blend_s seconds of smoothstep interpolation (root linear,
                 heading slerp, joints linear) bridge the two poses.
  time_scale     speed > 1 = faster, by linear resampling of root + joints.
  lint_clip      numbers + flags for a clip (continuity, speed, limits, floor,
                 tilt, FK consistency, self-collision).

Not done here: foot-contact cleanup. A blend moves the feet through the air or
across the floor; lint reports it (floor penetration, foot slide) so you can
look before spending GPU time.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from tools.safety import check_motion as check_motion_mod
from tools.safety import stage

KEYS = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w",
        "body_ang_vel_w")


# ============================================================================
# Quaternions (wxyz), vectorized.
# ============================================================================
def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  aw, ax, ay, az = np.moveaxis(a, -1, 0)
  bw, bx, by, bz = np.moveaxis(b, -1, 0)
  return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                   aw * bx + ax * bw + ay * bz - az * by,
                   aw * by - ax * bz + ay * bw + az * bx,
                   aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def qconj(q: np.ndarray) -> np.ndarray:
  return q * np.array([1.0, -1.0, -1.0, -1.0])


def qnormalize(q: np.ndarray) -> np.ndarray:
  return q / np.linalg.norm(q, axis=-1, keepdims=True)


def qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
  """Rotates vectors v [..., 3] by quaternions q [..., 4] (broadcasting)."""
  qv = np.concatenate([np.zeros(v.shape[:-1] + (1,)), v], axis=-1)
  return qmul(qmul(q, qv), qconj(q))[..., 1:]


def yaw_of(q: np.ndarray) -> float:
  w, x, y, z = q
  return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def qz(angle: float) -> np.ndarray:
  return np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])


def fix_sign(q: np.ndarray) -> np.ndarray:
  """Makes a [T, 4] quaternion track continuous (no sign flips between frames)."""
  q = q.copy()
  for t in range(1, len(q)):
    if np.dot(q[t], q[t - 1]) < 0:
      q[t] = -q[t]
  return q


def angular_velocity_world(quat: np.ndarray, dt: float) -> np.ndarray:
  """World-frame angular velocity of quats [T, B, 4] by central differences."""
  T = quat.shape[0]
  out = np.zeros(quat.shape[:-1] + (3,))
  if T < 3:
    return out
  rel = qmul(quat[2:], qconj(quat[:-2]))          # q(t+1) * q(t-1)^-1, world frame
  rel = np.where(rel[..., :1] < 0, -rel, rel)
  v = rel[..., 1:]
  n = np.linalg.norm(v, axis=-1, keepdims=True)
  angle = 2.0 * np.arctan2(n, rel[..., :1])
  axis = np.where(n > 1e-12, v / np.maximum(n, 1e-12), 0.0)
  out[1:-1] = axis * angle / (2.0 * dt)
  out[0], out[-1] = out[1], out[-2]
  return out


# ============================================================================
# The robot rig: FK of the training model + what lint needs from the profile.
# ============================================================================
class Rig:
  def __init__(self, train_xml: str, prof: dict, n_bodies: int):
    self.train_xml, self.prof, self.nb = train_xml, prof, n_bodies
    self.fk = stage._FK(train_xml, prof, n_bodies)  # pylint: disable=protected-access
    self.dt = float(prof["control_dt_s"])
    self.nj = len(prof["joints"])
    self.default = np.array(prof["default_pose"]["joint_pos"], float)
    self.limits = np.array(prof["limits"], float)
    self.feet = list(self.fk.feet)
    bp, _ = self.fk.poses(np.array([0.0, 0.0, float(prof["default_pose"]["root_pos"][2])]),
                          np.array([1.0, 0.0, 0.0, 0.0]), self.default)
    self.default_foot_z = float(bp[self.feet, 2].min())


def load_clip(path: str, nj: int | None = None) -> dict:
  m = {k: np.asarray(v) for k, v in np.load(path).items()}
  if nj is not None:
    for k in ("joint_pos", "joint_vel"):
      if m[k].shape[1] != nj:
        raise ValueError(
            f"{path}: {k} has {m[k].shape[1]} joints, the profile has {nj}. For r1_26 build "
            "and use the 24-joint r1 clips: the gate pads the head joints with zeros")
  return m


def save_clip(path: str, clip: dict) -> None:
  np.savez(path, **clip)


def duration_s(clip: dict) -> float:
  return (clip["joint_pos"].shape[0] - 1) / float(np.asarray(clip["fps"]).reshape(-1)[0])


# ============================================================================
# assemble: root + joints -> full clip.
# ============================================================================
def assemble(rig: Rig, root_pos: np.ndarray, root_quat: np.ndarray,
             joint_pos: np.ndarray, fps: float | None = None) -> dict:
  """Full ref.npz-style clip from pelvis pose and joint angles per frame."""
  T = joint_pos.shape[0]
  dt = rig.dt if fps is None else 1.0 / fps
  root_quat = fix_sign(qnormalize(root_quat))
  bp = np.zeros((T, rig.nb, 3))
  bq = np.zeros((T, rig.nb, 4))
  for t in range(T):
    bp[t], bq[t] = rig.fk.poses(root_pos[t], root_quat[t], joint_pos[t])
  for b in range(rig.nb):                      # keep each body's quat track continuous
    bq[:, b] = fix_sign(bq[:, b])
  return {
      "fps": np.array([1.0 / dt]),
      "joint_pos": joint_pos.copy(),
      "joint_vel": np.gradient(joint_pos, dt, axis=0) if T > 1 else np.zeros_like(joint_pos),
      "body_pos_w": bp, "body_quat_w": bq,
      "body_lin_vel_w": np.gradient(bp, dt, axis=0) if T > 1 else np.zeros_like(bp),
      "body_ang_vel_w": angular_velocity_world(bq, dt),
  }


def _restore_velocities(out: dict, src: dict, out0: int, src0: int, n: int, dyaw: float,
                        first: bool, last: bool) -> None:
  """Copies the source clip's own velocities into frames [out0, out0+n) of `out`.

  The source velocities (Playground converter) differ from our central
  differences by ~20 % at the fastest moves; keeping them inside unchanged
  segments keeps the training signal identical to the original. The first/last
  frame of a segment sits next to a blend (or a cut) where only the
  recomputed value is right, so they are copied only if first/last is True
  (= the segment starts/ends the whole clip or the slice).
  """
  a, b = (0 if first else 1), (n if last else n - 1)
  if b <= a:
    return
  r = qz(dyaw)
  for k in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
    v = src[k][src0 + a:src0 + b]
    if k != "joint_vel" and abs(dyaw) > 0:
      v = qrot(r, v)
    out[k][out0 + a:out0 + b] = v


def root_of(clip: dict) -> tuple:
  return clip["body_pos_w"][:, 0].copy(), clip["body_quat_w"][:, 0].copy(), clip["joint_pos"].copy()


# ============================================================================
# Edits.
# ============================================================================
def slice_clip(rig: Rig, clip: dict, t0: float, t1: float | None = None) -> dict:
  fps = float(np.asarray(clip["fps"]).reshape(-1)[0])
  i0 = max(0, int(round(t0 * fps)))
  i1 = clip["joint_pos"].shape[0] if t1 is None else min(clip["joint_pos"].shape[0], int(round(t1 * fps)))
  if i1 - i0 < 2:
    raise ValueError(f"slice [{t0}, {t1}) s has fewer than 2 frames")
  rp, rq, jp = root_of(clip)
  out = assemble(rig, rp[i0:i1], rq[i0:i1], jp[i0:i1], fps)
  _restore_velocities(out, clip, 0, i0, i1 - i0, 0.0, True, True)
  return out


def _smoothstep(x: np.ndarray) -> np.ndarray:
  return x * x * (3.0 - 2.0 * x)


def _slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
  return stage._slerp(q0, q1, a)  # pylint: disable=protected-access


def align_to(prev_end_pos, prev_end_quat, root_pos, root_quat):
  """Rigidly moves a clip's root track (yaw about z + xy shift) so frame 0 sits at the
  previous clip's last pelvis xy and heading. Returns (pos, quat, dyaw, shift)."""
  dyaw = yaw_of(prev_end_quat) - yaw_of(root_quat[0])
  r = qz(dyaw)
  rot = qrot(np.broadcast_to(r, root_pos.shape[:-1] + (4,)), root_pos)
  shift = np.array([prev_end_pos[0], prev_end_pos[1], 0.0]) - qrot(r, root_pos[0])
  shift[2] = 0.0
  return rot + shift, qmul(np.broadcast_to(r, root_quat.shape), root_quat), dyaw, shift


def chain(rig: Rig, clips: list, blend_s: float = 1.5, align: bool = True) -> dict:
  """Clips one after another. blend_s = 0 and align=False joins consecutive frames as they are."""
  dt = rig.dt
  n = int(round(blend_s / dt))
  if n == 0 and align:
    raise ValueError("blend_s = 0 needs align=False (frames are joined as they are)")
  rp, rq, jp = root_of(clips[0])
  rps, rqs, jps = [rp], [rq], [jp]
  segs = [(0, 0.0)]                          # (output start frame, yaw applied) per clip
  total = len(jp)
  last_pos, last_quat, last_jp = rp[-1], rq[-1], jp[-1]
  for nxt in clips[1:]:
    p, q, j = root_of(nxt)
    dyaw = 0.0
    if align:
      p, q, dyaw, _ = align_to(last_pos, last_quat, p, q)
    if n > 1:                                # interior frames; both ends already exist
      a = _smoothstep(np.arange(1, n) / n)
      bp = (1 - a)[:, None] * last_pos + a[:, None] * p[0]
      bq = np.stack([_slerp(last_quat, q[0], x) for x in a])
      bj = (1 - a)[:, None] * last_jp + a[:, None] * j[0]
      rps.append(bp), rqs.append(bq), jps.append(bj)
      total += n - 1
    rps.append(p), rqs.append(q), jps.append(j)
    segs.append((total, dyaw))
    total += len(j)
    last_pos, last_quat, last_jp = p[-1], q[-1], j[-1]
  out = assemble(rig, np.concatenate(rps), np.concatenate(rqs), np.concatenate(jps))
  for i, (clip, (o0, dyaw)) in enumerate(zip(clips, segs)):
    # blend_s = 0: frames are joined as they are, so each clip keeps its own velocities
    # at the join (for consecutive slices of one clip that is exactly the original)
    _restore_velocities(out, clip, o0, 0, clip["joint_pos"].shape[0], dyaw,
                        i == 0 or n == 0, i == len(clips) - 1 or n == 0)
  return out


def repeat(rig: Rig, clip: dict, times: int, blend_s: float = 1.5) -> dict:
  return chain(rig, [clip] * times, blend_s)


def time_scale(rig: Rig, clip: dict, speed: float) -> dict:
  """speed > 1 is faster. Linear resampling of the root track and joints."""
  if speed <= 0:
    raise ValueError("speed must be > 0")
  rp, rq, jp = root_of(clip)
  T = jp.shape[0]
  k = np.arange(0, (T - 1) / speed + 1e-9) * speed        # source frame index per new frame
  i0 = np.minimum(np.floor(k + 1e-9).astype(int), T - 1)
  i1 = np.minimum(i0 + 1, T - 1)
  f = (k - i0)[:, None]
  p = (1 - f) * rp[i0] + f * rp[i1]
  j = (1 - f) * jp[i0] + f * jp[i1]
  q = np.stack([_slerp(rq[a], rq[b], float(x)) if x > 1e-9 else rq[a]
                for a, b, x in zip(i0, i1, f[:, 0])])
  return assemble(rig, p, q, j, float(np.asarray(clip["fps"]).reshape(-1)[0]))


# ============================================================================
# Lint.
# ============================================================================
@dataclasses.dataclass
class LintLimits:
  """Flags, not physics. Same spirit and numbers as pipeline/prep_motion.py."""
  fk_mismatch_m: float = 1e-4
  max_joint_vel: float = 20.0       # rad/s, finite difference
  max_root_lin_vel: float = 3.0     # m/s
  max_root_ang_vel: float = 6.0     # rad/s
  max_tilt_deg: float = 45.0
  min_root_height_m: float = 0.45
  max_body_step_m: float = 0.10     # any body, one 20 ms frame (teleport detector)
  joint_excess_fail: float = 0.05   # rad beyond the hard range
  floor_margin_m: float = 0.02      # lowest foot origin below its standing height
  collision_extra_frac: float = 0.02  # more than the source's own colliding frames


def lint_clip(rig: Rig, clip: dict, baseline_collision_frac: float | None = None,
              lim: LintLimits = LintLimits(), collisions: bool = True,
              source: bool = False, baseline_min_foot_z: float | None = None) -> dict:
  """Metrics and FAIL/WARN flags for one clip. report['ok'] is False on any FAIL.

  source=True: the clip is an input as received (nothing of ours in it), so its
  own self-collision share is reported but not flagged, and a floor problem
  that the source clip itself has is a warning, not a failure.
  baseline_min_foot_z: lowest foot height of the source clip; an edited clip may
  go lim.floor_margin_m below it (default: below the standing foot height).
  """
  dt = 1.0 / float(np.asarray(clip["fps"]).reshape(-1)[0])
  jp, bp, bq = clip["joint_pos"], clip["body_pos_w"], clip["body_quat_w"]
  fails, warns, m = [], [], {}
  finite = all(np.isfinite(clip[k]).all() for k in KEYS)
  m["finite"] = bool(finite)
  if not finite:
    fails.append("non-finite values")
    return {"ok": False, "fails": fails, "warns": warns, "metrics": m}
  T = jp.shape[0]
  m["frames"], m["duration_s"] = int(T), round((T - 1) * dt, 3)
  for k in KEYS:
    if clip[k].shape[0] != T:
      fails.append(f"{k} has {clip[k].shape[0]} frames, joint_pos has {T}")
  # FK consistency (sampled: all frames for short clips)
  step = max(1, T // 400)
  err = 0.0
  for t in range(0, T, step):
    p, _ = rig.fk.poses(bp[t, 0], bq[t, 0], jp[t])
    err = max(err, float(np.abs(p - bp[t]).max()))
  m["fk_mismatch_m"] = err
  if err > lim.fk_mismatch_m:
    fails.append(f"body poses do not match forward kinematics ({err:.2g} m)")
  qn = np.abs(np.linalg.norm(bq, axis=-1) - 1).max()
  m["quat_norm_err"] = float(qn)
  if qn > 1e-6:
    fails.append(f"body quaternions not unit length ({qn:.2g})")
  # joint ranges
  ex = np.maximum(rig.limits[:, 0] - jp, jp - rig.limits[:, 1]).clip(min=0)
  m["joint_range_excess_rad"] = float(ex.max())
  if ex.max() > lim.joint_excess_fail:
    j = int(np.argmax(ex.max(0)))
    fails.append(f"{rig.prof['joints'][j]} {ex.max():.3f} rad past its range")
  # speeds from finite differences (what the robot has to do)
  jv = np.abs(np.diff(jp, axis=0)).max(1) / dt if T > 1 else np.zeros(1)
  m["max_joint_vel_rad_s"] = float(jv.max())
  if jv.max() > lim.max_joint_vel:
    warns.append(f"joint speed {jv.max():.1f} rad/s at {jv.argmax() * dt:.2f} s")
  lv = np.linalg.norm(np.diff(bp[:, 0], axis=0), axis=1) / dt if T > 1 else np.zeros(1)
  m["max_root_lin_vel_m_s"] = float(lv.max())
  if lv.max() > lim.max_root_lin_vel:
    warns.append(f"root speed {lv.max():.2f} m/s at {lv.argmax() * dt:.2f} s")
  dq = np.abs(np.sum(bq[1:, 0] * bq[:-1, 0], axis=1)).clip(0, 1) if T > 1 else np.ones(1)
  av = 2 * np.arccos(dq) / dt
  m["max_root_ang_vel_rad_s"] = float(av.max())
  if av.max() > lim.max_root_ang_vel:
    warns.append(f"root turn {av.max():.1f} rad/s at {av.argmax() * dt:.2f} s")
  step_m = np.linalg.norm(np.diff(bp, axis=0), axis=-1).max() if T > 1 else 0.0
  m["max_body_step_m"] = float(step_m)
  if step_m > lim.max_body_step_m:
    fails.append(f"a body jumps {step_m:.3f} m in one frame")
  # posture and floor
  tilt = np.degrees(np.arccos(np.clip(1 - 2 * (bq[:, 0, 1] ** 2 + bq[:, 0, 2] ** 2), -1, 1)))
  m["max_tilt_deg"], m["min_root_z_m"] = float(tilt.max()), float(bp[:, 0, 2].min())
  if tilt.max() > lim.max_tilt_deg:
    fails.append(f"pelvis tilt {tilt.max():.0f} deg")
  if bp[:, 0, 2].min() < lim.min_root_height_m:
    fails.append(f"pelvis height {bp[:, 0, 2].min():.2f} m")
  fz = bp[:, rig.feet, 2].min(1)
  m["min_foot_z_m"] = float(fz.min())
  m["foot_z_standing_m"] = rig.default_foot_z
  floor = rig.default_foot_z if baseline_min_foot_z is None else min(rig.default_foot_z, baseline_min_foot_z)
  if fz.min() < floor - lim.floor_margin_m:
    msg = f"foot {floor - fz.min():.3f} m below the floor at {fz.argmin() * dt:.2f} s"
    (warns if source else fails).append(msg + (" (as in the source clip)" if source else ""))
  # foot slide: horizontal motion of a foot while it is near the floor
  low = bp[:, rig.feet, 2] < rig.default_foot_z + 0.01
  fxy = np.linalg.norm(np.diff(bp[:, rig.feet, :2], axis=0), axis=-1) if T > 1 else np.zeros((1, len(rig.feet)))
  slide = np.where(low[1:] & low[:-1], fxy, 0.0)
  m["max_foot_slide_m_per_frame"] = float(slide.max())
  if collisions:
    r = check_motion_mod.check_motion(rig.train_xml, rig.prof, clip)
    m["self_collision_frac"] = float(r["collision_frac"])
    base = baseline_collision_frac if baseline_collision_frac is not None else 0.0
    if not source and r["collision_frac"] > base + lim.collision_extra_frac:
      warns.append(f"self-collision in {r['collision_frac']:.1%} of frames (source {base:.1%})")
  return {"ok": not fails, "fails": fails, "warns": warns, "metrics": m}
