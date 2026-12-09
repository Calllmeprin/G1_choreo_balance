"""Render a checkpoint to MP4: robot (left) next to the reference clip (right).

Why: `playground play` opens an interactive viewer, which is useless for
"put a video in the submission folder" or "show the judges a backup clip if
the live demo breaks". This writes a file, headless.

How it works:
  1. Roll the policy out in the SAME env the benchmark uses (play mode, world 0)
     and record the simulator's qpos after every control step (50 Hz).
  2. Rebuild the reference pose for the same step from the motion .npz
     (pelvis = body 0: body_pos_w[t, 0], body_quat_w[t, 0] (wxyz), joint_pos[t]).
  3. Render both with mujoco.Renderer and a camera that follows the pelvis,
     then glue the two images side by side.

Headless Linux/WSL: export MUJOCO_GL=egl (GPU) or MUJOCO_GL=osmesa (CPU).
Windows native: leave MUJOCO_GL unset.

Example:
  MUJOCO_GL=egl ~/mujoco_playground/.venv/bin/python pipeline/render_rollout.py \
      --motion=runs/dance2/ref.npz --checkpoint=runs/dance2/model_499.pt \
      --out=runs/dance2/demo.mp4 --episode_secs=19 --push_scale=1
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _sim  # pylint: disable=g-import-not-at-top,wrong-import-position


# ---------------------------------------------------------------------------
# Step 1: rollout + qpos recording.
# ---------------------------------------------------------------------------


def record_rollout(loaded: _sim.Loaded, max_steps: int) -> tuple[np.ndarray, int]:
  """Returns (qpos[T, nq], fail_step). fail_step = -1 if world 0 survived.

  The RSL-RL wrapper auto-resets a world that terminates, so the first
  non-timeout `done` is where the robot fell: we stop recording there
  instead of filming the teleport back to frame 0.
  """
  import torch  # pylint: disable=g-import-not-at-top

  sim = loaded.env.device_layer.sim
  obs, _ = loaded.vec.reset()
  frames, fail_step = [], -1
  for step in range(max_steps):
    with torch.no_grad():
      actions = loaded.policy(obs)
      obs, _, dones, extras = loaded.vec.step(actions)
    done = bool(dones[0].item())
    if "time_outs" in extras:
      timed_out = bool(extras["time_outs"][0].item())
    else:  # same fallback as benchmark.rollout: last step counts as timeout
      timed_out = step == max_steps - 1
    if done and not timed_out:
      fail_step = step
      break
    # Record AFTER the step so frame t matches reference frame t+1's timing;
    # at 50 Hz the 20 ms offset is invisible in the video.
    frames.append(sim.data.qpos[0].detach().cpu().numpy().copy())
    if done:  # timeout on the last step
      break
  return np.stack(frames), fail_step


# ---------------------------------------------------------------------------
# Step 2: reference qpos from the npz written by csv_to_npz.
# ---------------------------------------------------------------------------


def reference_qpos(npz_path: str, n: int, nq: int) -> np.ndarray | None:
  """[n, nq] reference qpos, or None if the layout does not match the model."""
  ref = np.load(npz_path)
  pos, quat, joints = ref["body_pos_w"][:, 0], ref["body_quat_w"][:, 0], ref["joint_pos"]
  if 7 + joints.shape[1] != nq:
    print(f"[render] reference has {joints.shape[1]} joints but model nq={nq};"
          " rendering robot only.", file=sys.stderr)
    return None
  idx = np.minimum(np.arange(1, n + 1), len(joints) - 1)  # clamp at clip end
  return np.concatenate([pos[idx], quat[idx], joints[idx]], axis=1)


# ---------------------------------------------------------------------------
# Step 3: render.
# ---------------------------------------------------------------------------


def render(model, qpos_seq: np.ndarray, width: int, height: int) -> list[np.ndarray]:
  """Renders qpos frames with a camera that tracks the pelvis."""
  import mujoco  # pylint: disable=g-import-not-at-top

  data = mujoco.MjData(model)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
  cam.trackbodyid = model.body("pelvis").id
  cam.distance, cam.elevation, cam.azimuth = 3.0, -15.0, 135.0
  out = []
  with mujoco.Renderer(model, height=height, width=width) as r:
    for q in qpos_seq:
      data.qpos[:] = q
      mujoco.mj_forward(model, data)  # kinematics only; no physics step
      r.update_scene(data, camera=cam)
      out.append(r.render().copy())
  return out


def main() -> int:
  p = argparse.ArgumentParser(description="Render policy vs reference to MP4.")
  p.add_argument("--motion", required=True)
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--out", required=True)
  p.add_argument("--episode_secs", type=float, default=10.0)
  p.add_argument("--push_scale", type=float, default=0.0,
                 help="1 = training-level pushes; shows balance on video.")
  p.add_argument("--device", default="cpu")
  p.add_argument("--impl", default=None)
  p.add_argument("--width", type=int, default=480)
  p.add_argument("--height", type=int, default=480)
  args = p.parse_args()

  loaded = _sim.load(args.motion, args.checkpoint, args.device, args.impl,
                     args.episode_secs, args.push_scale)
  model = loaded.env.device_layer.sim.mj_model
  max_steps = int(loaded.vec.max_episode_length)

  # 1) rollout, 2) reference, 3) render both and stack side by side.
  robot_q, fail_step = record_rollout(loaded, max_steps)
  ref_q = reference_qpos(args.motion, len(robot_q), model.nq)
  left = render(model, robot_q, args.width, args.height)
  frames = left
  if ref_q is not None:
    right = render(model, ref_q, args.width, args.height)
    frames = [np.concatenate([a, b], axis=1) for a, b in zip(left, right)]

  # 4) Write MP4 at the control rate; fall back to an .npz of qpos if
  #    imageio/ffmpeg is missing so the rollout is never lost.
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  fps = int(round(1.0 / loaded.control_dt))
  try:
    import imageio.v2 as imageio  # pylint: disable=g-import-not-at-top
    imageio.mimwrite(args.out, frames, fps=fps, macro_block_size=1)
  except Exception as e:  # pylint: disable=broad-except
    alt = os.path.splitext(args.out)[0] + "_qpos.npz"
    np.savez(alt, robot=robot_q, ref=ref_q if ref_q is not None else [])
    print(f"[render] video write failed ({e}); saved qpos to {alt}",
          file=sys.stderr)
    return 1

  status = (f"FELL at {fail_step * loaded.control_dt:.2f}s"
            if fail_step >= 0 else "survived")
  print(f"[render] {args.out}: {len(frames)} frames @ {fps} fps, {status}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
