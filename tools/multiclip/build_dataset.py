"""Multi-clip dataset for ONE tracking policy (CPU prep only, no training).

Why this works without touching the Playground env: G1WholeBodyTracking is a
reference-conditioned tracker. The actor sees the reference joints/velocities
and the reference torso pose, never a clip id or a phase. So training on one
long npz that contains N clips back to back already gives a multi-clip
policy; the env's adaptive failure-bin sampling (1 s bins over the whole npz)
then spends more episodes on the hard seconds of every clip.
Design + cost: docs/multiclip_design.md.

  python tools/multiclip/build_dataset.py tools/multiclip/example_dataset.yaml \
      --out ~/clips/multiclip/set_a.csv
  # then (NOT run tonight): ROBOT=g1_23 pipeline/new_clip.sh ~/clips/multiclip/set_a.csv 6000 <warm.pt>

dataset.yaml:
  join: stance | matched     # stance (default): every clip starts and ends in
                             # the default stance (blend in/out + short hold),
                             # so an episode that runs across a boundary sees
                             # a real "finish, stand, start next" transition.
                             # matched: chain_clips match + Hermite (shorter,
                             # no stance in between; more seams to learn).
  stance_hold_s: 0.5         # stance between clips (join: stance)
  stance_blend_s: 1.0
  clean: smooth,speed,limits # optional tools/motion_clean fixes, per clip too
  clips:
    - {csv: ..., start_s: 0, end_s: 60, weight: 1}
    - {csv: ..., weight: 2}  # weight = integer repeat count: the env samples
                             # time bins uniformly (+ adaptive), so repeating
                             # a clip is the only way to up-weight it without
                             # an env change (see design doc, option B)

Outputs: <out>.csv, <out>.seams.json (every boundary = a seam, for the seam
metrics), <out>.index.json (per clip: time range in the dataset, source,
share of sampled time, lint/clean flags) and a training-cost estimate.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools", "routine"))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import chain_clips  # pylint: disable=wrong-import-position
import prep_motion  # pylint: disable=wrong-import-position

# Measured on NUBNIB (RTX 5070 Ti Laptop, power-bound), 2026-12-10 queues:
# seconds per PPO iteration (24 steps/env) by robot and env count.
SEC_PER_ITER = {("g1_29", 4096): 0.89, ("g1_29", 8192): 1.27,
                ("g1_23", 4096): 0.94, ("r1", 4096): 0.84}
STEPS_PER_ENV = 24
CONTROL_DT = 0.02
# Reference point that is known to work: dance2 (225 s) / walk2 (238 s),
# scratch, 3000 it x 4096 envs -> survival 1.0 / 1.0 / 0.98 at push 0/1/2x
# (G1-23 and R1, night queue 2026-12-10). = this much experience per second
# of motion:
REF_EXP_PER_S = 3000 * 4096 * STEPS_PER_ENV * CONTROL_DT / 230.0


def estimate(total_s: float, robot: str, warm: bool, nworld: int = 4096) -> dict:
  """Iterations/hours so every second of motion gets the experience that the
  225-238 s single-clip runs needed (low), and 2x that (high: ASSUMPTION that
  mixing styles is harder than one long clip of one style).
  Warm start = half (ASSUMPTION, from 1000 warm it ~ 3000 scratch on dance2).
  4096 envs only: the 8192x500 vs 4096x1000 A/B (same samples) was WORSE at
  2x push (0.78/0.84 vs 0.88/0.98), so more envs do not replace iterations.
  """
  per_iter = nworld * STEPS_PER_ENV * CONTROL_DT          # sim-seconds / iter
  iters = REF_EXP_PER_S * total_s / per_iter * (0.5 if warm else 1.0)
  lo = int(np.ceil(max(iters, 1000) / 500) * 500)
  hi = 2 * lo
  spi = SEC_PER_ITER.get((robot, nworld), 0.9)
  return {"robot": robot, "nworld": nworld, "warm": warm,
          "iters": [lo, hi],
          "hours_laptop": [round(lo * spi / 3600, 1), round(hi * spi / 3600, 1)],
          "sim_s_per_motion_s_per_iter": round(per_iter / total_s, 2)}


def load_slice(c: dict) -> np.ndarray:
  raw = np.loadtxt(os.path.expanduser(c["csv"]), delimiter=",", ndmin=2)
  fps = float(c.get("fps", 30))
  m = prep_motion.slice_clip(raw, fps, float(c.get("start_s", 0)), c.get("end_s"))
  return chain_clips.resample(m, fps, float(c.get("speed", 1.0)), 30.0)


def build(spec: dict, base_dir: str = ".") -> tuple[np.ndarray, dict, dict]:
  """Returns (motion, seams sidecar, index)."""
  join = spec.get("join", "stance")
  clips = spec["clips"]
  # 1) optional per-clip cleaning, done on the slice before joining
  clean_default = spec.get("clean")
  cleaned = []
  for c in clips:
    fixes = c.get("clean", clean_default)
    if fixes:
      from tools.motion_clean import clean_motion as cm  # pylint: disable=import-outside-toplevel
      from robots import robot_config  # pylint: disable=import-outside-toplevel
      model = cm.Model(robot_config.load(spec.get("csv_robot", "g1_29")), None)
      m, rep = cm.clean(load_slice(c), 30.0, model, cm.Thresholds(),
                        fixes.split(","))
      cleaned.append((m, {"fixes": rep["fixes"],
                          "hard_flags_after": rep["after"]["hard_flags"]}))
    else:
      cleaned.append((load_slice(c), None))

  # 2) join through chain_clips: write each (cleaned) piece to a temp CSV
  #    so the chaining code path is the same one routines use
  import tempfile  # pylint: disable=import-outside-toplevel
  tmp = tempfile.mkdtemp(prefix="multiclip_")
  pieces, names = [], []
  for k, (c, (m, _)) in enumerate(zip(clips, cleaned)):
    p = os.path.join(tmp, f"{k:02d}_{os.path.basename(c['csv'])}")
    np.savetxt(p, m, delimiter=",", fmt="%.6f")
    for _ in range(int(c.get("weight", 1))):
      pieces.append({"csv": p})
      names.append(k)
  if join == "stance":
    # stance between every clip = chain [stance, clip, stance] per piece
    hold = float(spec.get("stance_hold_s", 0.5))
    sb = float(spec.get("stance_blend_s", 1.0))
    motion_parts, seams, segs, t0 = [], [], [], 0.0
    for p in pieces:
      m, side = chain_clips.build({"csv_robot": spec.get("csv_robot", "g1_29"),
                                   "fps": 30, "stance_hold_s": hold,
                                   "stance_blend_s": sb, "clips": [p]}, base_dir)
      if motion_parts:   # continue where the previous piece stopped (x/y/yaw)
        last = motion_parts[-1][-1]
        m = chain_clips.reanchor(m, last[0:2], chain_clips.yaw_of(last[3:7]))
      seams += [t0 + s for s in side["seams_s"]]
      segs += [{**s, "start_s": t0 + s["start_s"], "end_s": t0 + s["end_s"]}
               for s in side["segments"]]
      motion_parts.append(m)
      t0 += m.shape[0] / 30.0
    motion = np.concatenate(motion_parts)
    side = {"seams_s": [round(s, 4) for s in seams], "window_s": 0.5, "fps": 30.0,
            "duration_s": motion.shape[0] / 30.0, "segments": segs}
  elif join == "matched":
    motion, side = chain_clips.build(
        {"csv_robot": spec.get("csv_robot", "g1_29"), "fps": 30,
         "stance_hold_s": float(spec.get("stance_hold_s", 1.0)),
         "stance_blend_s": float(spec.get("stance_blend_s", 1.5)),
         "blend_s": "auto", "blend": "hermite",
         "match": spec.get("match", {"search_s": 1.0}), "clips": pieces},
        base_dir)
  else:
    raise ValueError(f"join must be stance or matched, got {join}")

  total = side["duration_s"]
  index = {"join": join, "duration_s": round(total, 2), "clips": []}
  for k, c in enumerate(clips):
    segs = [s for s, n in zip(side["segments"], names) if n == k]
    dur = sum(s["end_s"] - s["start_s"] for s in segs)
    index["clips"].append({
        "source": os.path.expanduser(c["csv"]),
        "slice_s": [c.get("start_s", 0), c.get("end_s")],
        "weight": int(c.get("weight", 1)),
        "ranges_s": [[round(s["start_s"], 2), round(s["end_s"], 2)] for s in segs],
        "share_of_time": round(dur / total, 3),
        "clean": cleaned[k][1]})
  index["stance_and_blend_share"] = round(
      1 - sum(x["share_of_time"] for x in index["clips"]), 3)
  return motion, side, index


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("spec")
  ap.add_argument("--out", required=True, help="dataset CSV path")
  ap.add_argument("--robot", default="g1_23", help="for the cost estimate")
  a = ap.parse_args(argv)
  with open(a.spec) as f:
    spec = yaml.safe_load(f)
  motion, side, index = build(spec, os.path.dirname(os.path.abspath(a.spec)))
  lint = prep_motion.lint_clip(motion, 30.0, 1.0)
  index["lint_flags"] = {k: v[:8] for k, v in lint["flags"].items()}
  index["estimate"] = [estimate(side["duration_s"], a.robot, w)
                       for w in (False, True)]
  out = os.path.abspath(os.path.expanduser(a.out))
  os.makedirs(os.path.dirname(out), exist_ok=True)
  np.savetxt(out, motion, delimiter=",", fmt="%.6f")
  base = os.path.splitext(out)[0]
  with open(base + ".seams.json", "w") as f:
    json.dump(side, f, indent=1)
  with open(base + ".index.json", "w") as f:
    json.dump(index, f, indent=1)
  print(f"wrote {out}: {side['duration_s']:.1f} s, {len(spec['clips'])} clips,"
        f" {len(side['seams_s'])} seams; stance/blend share"
        f" {index['stance_and_blend_share']:.0%}; lint {list(index['lint_flags']) or 'ok'}")
  for c in index["clips"]:
    print(f"  {os.path.basename(c['source']):26s} x{c['weight']}  share {c['share_of_time']:.0%}"
          f"  {c['ranges_s'][0]}")
  for e in index["estimate"]:
    print(f"  estimate {e['robot']} {e['nworld']} envs {'warm   ' if e['warm'] else 'scratch'}:"
          f" {e['iters'][0]}-{e['iters'][1]} it ~ {e['hours_laptop'][0]}-"
          f"{e['hours_laptop'][1]} h on the laptop")
  return 0


if __name__ == "__main__":
  sys.exit(main())
