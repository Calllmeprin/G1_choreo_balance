"""video_to_g1.py — license-clean fallback: monocular video -> Unitree G1 (29 DoF) motion CSV.

Pipeline (all pieces Apache-2.0 / BSD / MIT, no SMPL):
  1) MediaPipe Pose Landmarker (heavy) -> 33 metric 3D "world" landmarks per frame
     (origin at the hip centre, camera axes).
  2) Smooth landmarks in time (Savitzky-Golay), convert to robot axes, scale the
     human to G1 size.
  3) Per-frame differential IK with `mink` on the same G1 MJCF that MuJoCo Playground
     uses: pelvis + torso orientation, knee/ankle/elbow/wrist positions, flat feet.
  4) Write a CSV in the LAFAN1 / BeyondMimic layout the pipeline already eats:
       root_pos(3), root_quat_xyzw(4), 29 joint angles  @ 30 fps.

Known limits (by design, it is a fallback): no global translation (root x/y stays at
the origin; MediaPipe world landmarks are hip-centred), root height comes from the
lowest foot, single person only, hands/wrist twist are not tracked.

Usage:
  .venv/bin/python video_to_g1.py --video in.mp4 --out out.csv [--fps 30] [--preview preview.mp4]
"""
import argparse
import os

import cv2
import mink
import mujoco
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
import mediapipe as mp
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_XML = os.path.expanduser(
    "~/mujoco_playground/.local/github.com_google-deepmind_mujoco_menagerie/HEAD/unitree_g1/g1_mjlab.xml")
MODEL_TASK = os.path.join(HERE, "models", "pose_landmarker_heavy.task")

# MediaPipe landmark indices we use.
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28
L_HEEL, R_HEEL, L_TOE, R_TOE = 29, 30, 31, 32

# G1 reference sizes (m), measured from the MJCF in its default pose (see robot_sizes()).
PELVIS_STAND_Z = 0.79  # G1 pelvis height standing with straight legs (LAFAN1 clips stand at ~0.79-0.80)


# ---------------------------------------------------------------------------
# 1) Video -> landmarks
# ---------------------------------------------------------------------------
def extract_landmarks(video_path):
  """Returns (T,33,3) metric world landmarks (camera axes), (T,33) visibility, fps."""
  cap = cv2.VideoCapture(video_path)
  fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
  opts = vision.PoseLandmarkerOptions(
      base_options=BaseOptions(model_asset_path=MODEL_TASK),
      running_mode=vision.RunningMode.VIDEO, num_poses=1,
      min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
  pts, vis = [], []
  with vision.PoseLandmarker.create_from_options(opts) as lm:
    i = 0
    while True:
      ok, frame = cap.read()
      if not ok:
        break
      img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
      res = lm.detect_for_video(img, int(i * 1000.0 / fps))
      if res.pose_world_landmarks:
        w = res.pose_world_landmarks[0]
        pts.append([[p.x, p.y, p.z] for p in w])
        vis.append([p.visibility for p in w])
      else:  # no person: repeat last frame (or NaN at the start)
        pts.append(pts[-1] if pts else [[np.nan] * 3] * 33)
        vis.append([0.0] * 33)
      i += 1
  cap.release()
  pts = np.asarray(pts, dtype=np.float64)
  # Back-fill leading NaNs with the first detected frame.
  good = ~np.isnan(pts[:, 0, 0])
  if not good.any():
    raise RuntimeError("no person detected in the video")
  pts[:np.argmax(good)] = pts[np.argmax(good)]
  return pts, np.asarray(vis), fps


def to_robot_axes(p):
  """MediaPipe camera axes (x right, y down, z away from camera) -> robot world
  (X toward the camera = subject's forward when facing it, Y = subject's left, Z up)."""
  return np.stack([-p[..., 2], p[..., 0], -p[..., 1]], axis=-1)


def smooth(x, fps, window_s=0.3):
  """Savitzky-Golay along time; window ~0.3 s, cubic."""
  win = max(5, int(round(window_s * fps)) | 1)
  if x.shape[0] <= win:
    return x
  return savgol_filter(x, win, 3, axis=0)


# ---------------------------------------------------------------------------
# 2) Geometry helpers
# ---------------------------------------------------------------------------
def frame_from_axes(fwd_hint, left, up_hint=None):
  """Rotation matrix with columns (x=forward, y=left, z=up), orthonormalised from `left` and an up hint."""
  y = left / (np.linalg.norm(left) + 1e-9)
  up = np.array([0, 0, 1.0]) if up_hint is None else up_hint / (np.linalg.norm(up_hint) + 1e-9)
  x = np.cross(y, up)
  x /= np.linalg.norm(x) + 1e-9
  z = np.cross(x, y)
  return np.stack([x, y, z], axis=1)


def smooth_rotations(mats, fps, window_s=0.4):
  """Sign-continuous quaternion Savitzky-Golay smoothing of a (T,3,3) rotation sequence."""
  q = R.from_matrix(mats).as_quat()
  for t in range(1, len(q)):
    if np.dot(q[t], q[t - 1]) < 0:
      q[t] = -q[t]
  q = smooth(q, fps, window_s)
  q /= np.linalg.norm(q, axis=1, keepdims=True)
  return R.from_quat(q).as_matrix()


def robot_sizes(model, data):
  """Leg / arm lengths of the G1 in its zero pose, used to scale the human."""
  mujoco.mj_resetData(model, data)
  data.qpos[2] = 0.79
  data.qpos[3] = 1.0
  mujoco.mj_forward(model, data)
  b = lambda n: data.body(n).xpos.copy()
  leg = np.linalg.norm(b("left_hip_pitch_link") - b("left_knee_link")) + \
        np.linalg.norm(b("left_knee_link") - b("left_ankle_roll_link"))
  arm = np.linalg.norm(b("left_shoulder_pitch_link") - b("left_elbow_link")) + \
        np.linalg.norm(b("left_elbow_link") - b("left_wrist_yaw_link"))
  return leg, arm


# ---------------------------------------------------------------------------
# 3) IK
# ---------------------------------------------------------------------------
def retarget(world, fps, xml_path, ik_iters=12):
  model = mujoco.MjModel.from_xml_path(xml_path)
  data = mujoco.MjData(model)
  leg_r, arm_r = robot_sizes(model, data)

  T = world.shape[0]
  hip_c = 0.5 * (world[:, L_HIP] + world[:, R_HIP])
  sh_c = 0.5 * (world[:, L_SH] + world[:, R_SH])
  leg_h = np.median(np.linalg.norm(world[:, L_HIP] - world[:, L_KN], axis=1) +
                    np.linalg.norm(world[:, L_KN] - world[:, L_AN], axis=1))
  arm_h = np.median(np.linalg.norm(world[:, L_SH] - world[:, L_EL], axis=1) +
                    np.linalg.norm(world[:, L_EL] - world[:, L_WR], axis=1))
  s_leg, s_arm = leg_r / leg_h, arm_r / arm_h
  print(f"[retarget] human leg {leg_h:.3f} m, arm {arm_h:.3f} m -> scale leg {s_leg:.2f}, arm {s_arm:.2f}")

  # Root height: the robot's standing pelvis height, lowered by however much the (scaled)
  # human hip drops below its own standing height (95th percentile of hip-above-lowest-foot).
  foot_z = np.min(world[:, [L_HEEL, R_HEEL, L_TOE, R_TOE], 2], axis=1)
  h = hip_c[:, 2] - foot_z
  root_z = smooth(PELVIS_STAND_Z - s_leg * (np.percentile(h, 95) - h), fps, 0.5)

  cfg = mink.Configuration(model)
  # Start from a standing pose.
  q0 = np.zeros(model.nq)
  q0[2], q0[3] = 0.79, 1.0
  cfg.update(q0)

  pelvis_t = mink.FrameTask("pelvis", "body", position_cost=10.0, orientation_cost=5.0)
  torso_t = mink.FrameTask("torso_link", "body", position_cost=0.0, orientation_cost=3.0)
  pos_tasks = {}
  for side in ("left", "right"):
    pos_tasks[f"{side}_knee_link"] = mink.FrameTask(f"{side}_knee_link", "body", position_cost=2.0, orientation_cost=0.0)
    pos_tasks[f"{side}_ankle_roll_link"] = mink.FrameTask(f"{side}_ankle_roll_link", "body", position_cost=8.0, orientation_cost=1.0)
    pos_tasks[f"{side}_elbow_link"] = mink.FrameTask(f"{side}_elbow_link", "body", position_cost=2.0, orientation_cost=0.0)
    pos_tasks[f"{side}_wrist_yaw_link"] = mink.FrameTask(f"{side}_wrist_yaw_link", "body", position_cost=4.0, orientation_cost=0.0)
  # Posture: weak pull to the zero pose everywhere, strong on the 6 wrist joints, which
  # MediaPipe does not observe (otherwise IK uses them to reach and they drift to limits).
  post_cost = np.full(model.nv, 0.05)
  post_cost[:6] = 0.0  # floating base
  for j in range(model.njnt):
    if "wrist" in model.joint(j).name:
      post_cost[model.jnt_dofadr[j]] = 2.0
  posture = mink.PostureTask(model, cost=post_cost)
  posture.set_target(q0)
  tasks = [pelvis_t, torso_t, posture, *pos_tasks.values()]
  limits = [mink.ConfigurationLimit(model)]

  # Limb chains: (robot proximal, mid, distal body, human proximal, mid, distal landmark).
  # Targets use the *robot's* segment lengths along the *human's* segment directions, so
  # they are always reachable (no stretching, fewer shoulder flips).
  chains = []
  for side, (sh, el, wr, hp, kn, an) in {"left": (L_SH, L_EL, L_WR, L_HIP, L_KN, L_AN),
                                          "right": (R_SH, R_EL, R_WR, R_HIP, R_KN, R_AN)}.items():
    chains.append((f"{side}_hip_pitch_link", f"{side}_knee_link", f"{side}_ankle_roll_link", hp, kn, an))
    chains.append((f"{side}_shoulder_pitch_link", f"{side}_elbow_link", f"{side}_wrist_yaw_link", sh, el, wr))
  cfg.update(q0)
  seg = {}
  for p_, m_, d_, *_ in chains:
    seg[m_] = np.linalg.norm(cfg.data.body(m_).xpos - cfg.data.body(p_).xpos)
    seg[d_] = np.linalg.norm(cfg.data.body(d_).xpos - cfg.data.body(m_).xpos)
  unit = lambda v: v / (np.linalg.norm(v) + 1e-9)

  # Temporal smoothness: pull every joint toward the previous frame's solution.
  smooth_cost = np.full(model.nv, 0.3)
  smooth_cost[:6] = 0.0
  smooth_t = mink.PostureTask(model, cost=smooth_cost)
  smooth_t.set_target(q0)
  tasks.append(smooth_t)

  # Pelvis / torso orientations for all frames, then smoothed on the quaternion level.
  # MediaPipe sometimes swaps or snaps the hip line when the person turns; smoothing
  # (after making quaternion signs continuous) removes most of the resulting root spin.
  pel_all = np.stack([frame_from_axes(None, world[t, L_HIP] - world[t, R_HIP],
                                      0.3 * (sh_c[t] - hip_c[t]) + np.array([0, 0, 0.7])) for t in range(T)])
  tor_all = np.stack([frame_from_axes(None, world[t, L_SH] - world[t, R_SH], sh_c[t] - hip_c[t]) for t in range(T)])
  pel_all, tor_all = smooth_rotations(pel_all, fps), smooth_rotations(tor_all, fps)

  out = np.zeros((T, 7 + 29))
  dt = 1.0 / fps
  for t in range(T):
    w = world[t]
    pel_R, tor_R = pel_all[t], tor_all[t]
    pelvis_pos = np.array([0.0, 0.0, root_z[t]])
    pelvis_t.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(pel_R), pelvis_pos))
    torso_t.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(tor_R), np.zeros(3)))
    # Flat feet with the pelvis heading.
    yaw = np.arctan2(pel_R[1, 0], pel_R[0, 0])
    foot_rot = mink.SO3.from_matrix(R.from_euler("z", yaw).as_matrix())
    smooth_t.set_target(cfg.q.copy())

    for _ in range(ik_iters):
      for p_, m_, d_, hp_, hm_, hd_ in chains:
        mid = cfg.data.body(p_).xpos + seg[m_] * unit(w[hm_] - w[hp_])
        dist = cfg.data.body(m_).xpos + seg[d_] * unit(w[hd_] - w[hm_])
        pos_tasks[m_].set_target(mink.SE3.from_rotation_and_translation(mink.SO3.identity(), mid))
        rot = foot_rot if "ankle" in d_ else mink.SO3.identity()
        pos_tasks[d_].set_target(mink.SE3.from_rotation_and_translation(rot, dist))
      vel = mink.solve_ik(cfg, tasks, dt, solver="daqp", damping=1e-2, limits=limits)
      cfg.integrate_inplace(vel, dt)
    q = cfg.q.copy()
    out[t, 0:3] = q[0:3]
    out[t, 3:7] = q[[4, 5, 6, 3]]  # MuJoCo wxyz -> CSV xyzw
    out[t, 7:] = q[7:36]
  return out


def ground_feet(motion, xml_path, fps):
  """Shift the root height per frame so the lower foot sits on the floor (no sinking or
  floating), matching the foot height seen in the LAFAN1 G1 clips.
  Jumps are flattened by this; acceptable for a fallback."""
  model = mujoco.MjModel.from_xml_path(xml_path)
  data = mujoco.MjData(model)

  def lowest_foot(row):
    data.qpos[0:3] = row[0:3]
    data.qpos[3:7] = row[[6, 3, 4, 5]]
    data.qpos[7:36] = row[7:]
    mujoco.mj_kinematics(model, data)
    return min(data.site("left_foot").xpos[2], data.site("right_foot").xpos[2])

  z_floor = 0.009  # LAFAN1 G1 clips keep the lower foot site ~9 mm above the floor (measured on dance2)
  dz = np.array([z_floor - lowest_foot(r) for r in motion])
  out = motion.copy()
  out[:, 2] += smooth(dz, fps, 0.2)
  return out


# ---------------------------------------------------------------------------
# 4) Optional preview render (robot only), CPU EGL/OSMesa
# ---------------------------------------------------------------------------
def render_preview(csv_motion, fps, xml_path, out_mp4, size=480):
  model = mujoco.MjModel.from_xml_path(xml_path)
  data = mujoco.MjData(model)
  r = mujoco.Renderer(model, size, size)
  cam = mujoco.MjvCamera()
  cam.distance, cam.elevation, cam.azimuth = 3.0, -15, 180
  vw = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
  for row in csv_motion:
    data.qpos[0:3] = row[0:3]
    data.qpos[3:7] = row[[6, 3, 4, 5]]
    data.qpos[7:36] = row[7:]
    mujoco.mj_forward(model, data)
    cam.lookat[:] = data.qpos[0:3]
    r.update_scene(data, cam)
    vw.write(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
  vw.release()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--video", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--xml", default=DEFAULT_XML)
  ap.add_argument("--fps", type=float, default=30.0, help="output fps (LAFAN1 CSVs are 30)")
  ap.add_argument("--preview", default=None, help="optional robot-only preview mp4")
  a = ap.parse_args()

  pts, vis, vfps = extract_landmarks(a.video)
  print(f"[mediapipe] {len(pts)} frames @ {vfps:.1f} fps, mean visibility {vis.mean():.2f}")
  world = smooth(to_robot_axes(pts), vfps)
  # Resample to the output fps.
  if abs(vfps - a.fps) > 1e-3:
    t_in = np.arange(len(world)) / vfps
    t_out = np.arange(0, t_in[-1] + 1e-9, 1.0 / a.fps)
    world = np.stack([np.stack([np.interp(t_out, t_in, world[:, j, k]) for k in range(3)], -1)
                      for j in range(33)], 1)
  motion = retarget(world, a.fps, a.xml)
  # Final light joint-space smoothing (0.2 s) to remove IK chatter; keeps joint limits
  # because a Savitzky-Golay filter of in-range signals overshoots only marginally.
  motion[:, 7:] = smooth(motion[:, 7:], a.fps, 0.2)
  motion = ground_feet(motion, a.xml, a.fps)
  np.savetxt(a.out, motion, delimiter=",", fmt="%.6f")
  print(f"[retarget] wrote {a.out}: {motion.shape[0]} frames x {motion.shape[1]} cols @ {a.fps} fps")
  if a.preview:
    render_preview(motion, a.fps, a.xml, a.preview)
    print(f"[preview] {a.preview}")


if __name__ == "__main__":
  main()
