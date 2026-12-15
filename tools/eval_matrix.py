#!/usr/bin/env python3
"""Organizer-style test matrix: one policy, one clip, many changed environments.

  python tools/eval_matrix.py --onnx <policy.onnx> --motion <ref.npz> \
      --train_xml <g1_23_scene.xml> --out_dir runs/eval_matrix_1214/<name>

One factor at a time plus a few combined cells, --seeds rollouts per cell, built
on tools/safety/sim.py (MuJoCo CPU). An episode ends on a fall (the training
termination rules). The score is a PROXY: the organizers' formula is unknown.
Change it with --score <json> (keys of SCORE below).

Not modelled: initial yaw offset, terrain bumps.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys

import mujoco
import numpy as np
import yaml

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(REPO, "tools"))
sys.path.insert(0, os.path.join(REPO, "tools", "thai_motions"))
from check_swing import lift_ratio  # pylint: disable=g-import-not-at-top
from safety import config, sim

SCORE = {"body_sigma_m": 0.10, "joint_sigma_rad": 0.30, "body_weight": 0.5,
         "init_joint_noise_rad": 0.02}

CELLS = {
    "nominal": {},
    **{f"friction_x{v}": {"friction_scale": v} for v in (0.4, 0.6, 1.2)},
    **{f"mass_x{v}": {"mass_scale": v} for v in (0.85, 1.15)},
    "torso_+2kg": {"torso_payload_kg": 2.0},
    **{f"gains_x{v}": {"kp_scale": v, "kd_scale": v} for v in (0.8, 1.2)},
    **{f"motor_x{v}": {"motor_scale": v} for v in (0.6, 0.3)},
    **{f"latency_{n}step": {"latency_steps": [n, n]} for n in (1, 2)},
    "action_noise_0.05": {"action_noise": 0.05},
    "action_noise_0.15": {"action_noise": 0.15},
    "obs_noise_x1": {"obs_noise_scale": 1.0},
    "obs_noise_x2": {"obs_noise_scale": 2.0},
    **{f"push_x{v}": {"push_scale": v} for v in (1.0, 1.5, 2.0)},
    "init_pose_noise_0.1": {"init_joint_noise": 0.1},
    **{f"slope_{d}deg_{ax}": {"slope_deg": d, "slope_axis": ax} for d in (2, 4) for ax in ("pitch", "roll")},
    "combined_mild": {"friction_scale": 0.7, "mass_scale": 1.05, "kp_scale": 0.9, "kd_scale": 0.9,
                      "latency_steps": [1, 1], "obs_noise_scale": 1.0, "push_scale": 1.0},
    "combined_hard": {"friction_scale": 0.5, "mass_scale": 1.1, "torso_payload_kg": 2.0, "kp_scale": 0.85,
                      "kd_scale": 0.85, "latency_steps": [1, 2], "obs_noise_scale": 1.0, "push_scale": 1.5},
}

# Shown in the table but left out of the robust score: a tilted floor gives a
# travelling clip a false height error; 30 % motor strength is beyond plausible.
INFO_ONLY = tuple(c for c in CELLS if c.startswith("slope_")) + ("motor_x0.3",)

_build = sim.build_model


def _build_with_extras(assets, sc, foot_patterns):
  """sim.build_model plus the two perturbations it does not know."""
  sm = _build(assets, sc, foot_patterns)
  sm.model.actuator_forcerange[sm.act] *= sc.get("motor_scale", 1.0)
  a = np.radians(sc.get("slope_deg", 0.0))
  if a:
    # Tilt the floor about the origin, gravity stays vertical. The reference
    # stays flat, so a clip that travels far also gets a height error.
    axis = [0.0, 1.0, 0.0] if sc["slope_axis"] == "pitch" else [1.0, 0.0, 0.0]
    for g in sm.floor_geoms:
      mujoco.mju_axisAngle2Quat(sm.model.geom_quat[g], np.array(axis), a)
      sm.model.geom_sameframe[g] = 0  # else MuJoCo ignores the new quat
  return sm


sim.build_model = _build_with_extras


class _NoisyPolicy:
  def __init__(self, session, std, seed):
    self.s, self.std, self.rng = session, std, np.random.default_rng(seed + 1000)

  def get_inputs(self):
    return self.s.get_inputs()

  def run(self, out, feed):
    a = self.s.run(out, feed)[0]
    return [a + self.rng.normal(0.0, self.std, a.shape).astype(a.dtype)]


def score(completed, body_err, joint_err, cfg):
  """PROXY score 0..100: fraction of the clip survived x tracking quality."""
  w = cfg["body_weight"]
  track = w * np.exp(-body_err / cfg["body_sigma_m"]) + (1 - w) * np.exp(-joint_err / cfg["joint_sigma_rad"])
  return 100.0 * completed * track


_W = {}


def _init(args, score_cfg):
  with open(os.path.join(REPO, "robots", "profiles", f"{args.robot}.yaml"), encoding="utf-8") as f:
    prof = yaml.safe_load(f)
  session = sim.make_session(args.onnx)
  width = int(session.get_inputs()[0].shape[1])
  terms = (sim.obs_terms_from_train_spec(args.obs_spec, len(prof["joints"])) if args.obs_spec
           else sim.pick_obs_terms(prof, width))
  assets = sim.Assets(profile=prof, train_xml=args.train_xml, official_xml=None,
                      motion=sim.load_motion(args.motion, len(prof["joints"])), onnx_path=args.onnx,
                      obs_terms=terms, train_body_names=sim.train_body_names(args.train_xml))
  _W.update(assets=assets, session=session, score=score_cfg, model=mujoco.MjModel.from_xml_path(args.train_xml),
            cfg=config.load_config([], [], profile="ness"))


def _body_pos(model, data, joints, q):
  """Tracked body positions relative to an upright pelvis."""
  data.qpos[:] = 0
  data.qpos[2], data.qpos[3] = 0.76, 1.0
  data.qpos[[model.jnt_qposadr[model.joint(j).id] for j in joints]] = q
  mujoco.mj_kinematics(model, data)
  names = ("left_knee_link", "right_knee_link", "left_ankle_roll_link", "right_ankle_roll_link",
           "left_elbow_link", "right_elbow_link", "left_wrist_roll_link", "right_wrist_roll_link")
  return np.array([data.body(n).xpos for n in names]) - data.body("pelvis").xpos


def _episode(job):
  cell, seed = job
  sc = dict(CELLS[cell])
  assets, scfg, model = _W["assets"], _W["score"], _W["model"]
  joints = assets.profile["joints"]
  # Seeded start-pose noise: without it deterministic cells repeat one rollout.
  std = sc.pop("init_joint_noise", scfg["init_joint_noise_rad"])
  motion = dict(assets.motion)
  motion["joint_pos"] = motion["joint_pos"].copy()
  motion["joint_pos"][0] += np.random.default_rng(seed + 2000).normal(0.0, std, len(joints))
  session = _W["session"]
  noise = sc.pop("action_noise", 0.0)
  if noise:
    session = _NoisyPolicy(session, noise, seed)
  run_assets = sim.Assets(**{**vars(assets), "motion": motion})
  log = sim.rollout(run_assets, _W["cfg"], cell, sc, seed, session)

  data = mujoco.MjData(model)
  per_ctrl = int(round(log.ctrl_dt / log.sim_dt))
  got = np.array(log.q[::per_ctrl])
  ref = assets.motion["joint_pos"][:len(got)]
  joint_err = float(np.sqrt(np.mean((got - ref) ** 2)))
  body_err = float(np.mean([np.linalg.norm(_body_pos(model, data, joints, a) - _body_pos(model, data, joints, b), axis=1)
                            for a, b in zip(got[::5], ref[::5])]))
  completed = 1.0 if not log.fell else log.steps_done / log.steps_planned
  return {"cell": cell, "seed": seed, "fell": log.fell, "reason": log.fall_reason, "completed": completed,
          "joint_rms_rad": joint_err, "body_err_m": body_err,
          "torso_err_m": float(np.mean(log.torso_err)) if log.torso_err else None,
          "lift": lift_ratio(model, joints, got, ref),
          "score": float(score(completed, body_err, joint_err, scfg))}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--onnx", required=True)
  ap.add_argument("--motion", required=True)
  ap.add_argument("--train_xml", required=True)
  ap.add_argument("--out_dir", required=True)
  ap.add_argument("--robot", default="g1_23")
  ap.add_argument("--obs_spec", help="obs_plan.json of a kit-layout training export")
  ap.add_argument("--seeds", type=int, default=20)
  ap.add_argument("--workers", type=int, default=4)
  ap.add_argument("--cells", help="comma list (default: all)")
  ap.add_argument("--score", help="JSON file overriding SCORE keys")
  args = ap.parse_args()
  scfg = dict(SCORE)
  if args.score:
    with open(args.score, encoding="utf-8") as f:
      scfg.update(json.load(f))
  assert score(1, 0, 0, scfg) == 100 and score(0.5, 0, 0, scfg) == 50  # formula sanity
  cells = args.cells.split(",") if args.cells else list(CELLS)
  jobs = [(c, s) for c in cells for s in range(args.seeds)]
  with mp.Pool(args.workers, _init, (args, scfg)) as pool:
    eps = pool.map(_episode, jobs, chunksize=1)

  rows = []
  for c in cells:
    e = [x for x in eps if x["cell"] == c]
    lifts = [x["lift"] for x in e if x["lift"] is not None]
    rows.append({"cell": c, "survival": float(np.mean([not x["fell"] for x in e])),
                 **{k: float(np.mean([x[k] for x in e])) for k in ("completed", "joint_rms_rad", "body_err_m", "score")},
                 "lift": float(np.median(lifts)) if lifts else None,
                 "fail": next((x["reason"] for x in e if x["fell"]), "")})
  gated = [r for r in rows if r["cell"] not in INFO_ONLY] or rows
  summary = {"info_only": [c for c in cells if c in INFO_ONLY], "onnx": args.onnx, "motion": args.motion, "seeds": args.seeds, "score_cfg": scfg,
             "robust_min": min(r["score"] for r in gated),
             "robust_mean": float(np.mean([r["score"] for r in gated])),
             "nominal": next((r["score"] for r in rows if r["cell"] == "nominal"), None),
             "worst": [r["cell"] for r in sorted(gated, key=lambda r: (r["survival"], r["score"]))[:5]]}
  os.makedirs(args.out_dir, exist_ok=True)
  with open(os.path.join(args.out_dir, "score.json"), "w", encoding="utf-8") as f:
    json.dump({"summary": summary, "cells": rows, "episodes": eps}, f, indent=1)
  md = ["| cell | survival | completed | joint rms rad | body err m | foot lift | PROXY score | first fall |",
        "|---|---:|---:|---:|---:|---:|---:|---|"]
  for r in rows:
    lift = "-" if r["lift"] is None else f"{r['lift']:.2f}"
    md.append(f"| {r['cell']} | {r['survival']:.2f} | {r['completed']:.2f} | {r['joint_rms_rad']:.3f} |"
              f" {r['body_err_m']:.3f} | {lift} | {r['score']:.1f} | {r['fail']} |")
  with open(os.path.join(args.out_dir, "matrix.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(md) + "\n")
  print("\n".join(md))
  print(json.dumps(summary, indent=1))


if __name__ == "__main__":
  main()
