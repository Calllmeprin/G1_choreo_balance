"""Batch: retarget G1-29 clips to G1-23 / R1 by IK and tabulate vs column-drop.

  python tools/retarget/report.py --out_dir runs/retarget_1211 \
      --robots g1_23,r1 clip1.csv[:fps] clip2.csv ...

Writes <out_dir>/<robot>/<clip>_ik.csv, <clip>.json and <out_dir>/report.md.
CPU only; one process per (clip, robot).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare  # pylint: disable=wrong-import-position
import robot_ik  # pylint: disable=wrong-import-position

# "Meaningfully different": column-drop tilts the anchor (torso) by > 10 deg
# on > 5 % of frames, or skates the feet > 1 cm/s more than the source.
TORSO_DEG, TORSO_FRAC, SKATE_CMS = 10.0, 0.05, 1.0
BLEND = float(os.environ.get("RETARGET_TORSO_BLEND", 1.0))


def job(args):
  clip, fps, robot, out_dir = args
  name = os.path.splitext(os.path.basename(clip))[0]
  d = os.path.join(out_dir, robot)
  os.makedirs(d, exist_ok=True)
  ik_csv = os.path.join(d, f"{name}_ik.csv")
  src = np.loadtxt(clip, delimiter=",", ndmin=2)
  out, info = robot_ik.retarget(src, robot, verbose=False, torso_blend=BLEND)
  np.savetxt(ik_csv, out, delimiter=",", fmt="%.6f")
  r = compare.compare(robot, clip, ik_csv, fps)
  r["ik_seconds"] = info["seconds"]
  r["fps"] = fps
  with open(os.path.join(d, f"{name}.json"), "w") as f:
    json.dump(r, f, indent=1)
  return r


def verdict(r) -> str:
  dr = r["drop"]
  why = []
  if r["drop_torso_deg_over10_frac"] > TORSO_FRAC:
    why.append(f"torso>10deg {100 * r['drop_torso_deg_over10_frac']:.0f}% of frames")
  if dr["skate_cms"] - r["src_skate_cms"] > SKATE_CMS:
    why.append(f"+{dr['skate_cms'] - r['src_skate_cms']:.1f} cm/s skate")
  return ("YES: " + ", ".join(why)) if why else "no"


def table(rows) -> str:
  h = ("| clip | robot | s | torso err deg mean/p95/max drop | IK | hand cm drop/IK |"
       " CoM cm drop/IK | skate cm/s src/drop/IK | sole mm drop/IK | soft-lim frac drop/IK | jvel p99 drop/IK |"
       " worst drop windows (s: deg) | IK meaningfully different? |\n|" + "---|" * 13)
  out = [h]
  for r in rows:
    d, k = r["drop"], r["ik"]
    win = ", ".join(f"{w['t_s']}: {w['torso_deg']}" for w in r.get("drop_worst_windows", []))
    out.append(
        f"| {r['clip']} | {r['robot']} | {r['frames'] / r['fps']:.0f} |"
        f" {d['torso_deg_mean']:.1f}/{d['torso_deg_p95']:.1f}/{d['torso_deg_max']:.1f} |"
        f" {k['torso_deg_mean']:.2f}/{k['torso_deg_p95']:.2f}/{k['torso_deg_max']:.2f} |"
        f" {100 * d['hand_m_mean']:.1f}/{100 * k['hand_m_mean']:.1f} |"
        f" {d['com_cm_mean']:.1f}/{k['com_cm_mean']:.1f} |"
        f" {r['src_skate_cms']:.1f}/{d['skate_cms']:.1f}/{k['skate_cms']:.1f} |"
        f" {d['sole_mm']:.1f}/{k['sole_mm']:.1f} |"
        f" {d['lim_soft_frac']:.2f}/{k['lim_soft_frac']:.2f} |"
        f" {d['jvel_p99_rads']:.1f}/{k['jvel_p99_rads']:.1f} | {win} | {verdict(r)} |")
  return "\n".join(out)


def main(argv=None) -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("clips", nargs="+", help="clip.csv or clip.csv:fps (default fps 30)")
  p.add_argument("--robots", default="g1_23,r1")
  p.add_argument("--out_dir", required=True)
  p.add_argument("--workers", type=int, default=8)
  a = p.parse_args(argv)
  for r in a.robots.split(","):  # export MJCFs once, before the pool
    robot_ik.mjcf_path(r)
  robot_ik.mjcf_path(robot_ik.SOURCE_ROBOT)
  jobs = []
  for c in a.clips:
    path, _, fps = c.partition(":")
    for r in a.robots.split(","):
      jobs.append((os.path.abspath(path), float(fps or 30), r, a.out_dir))
  with ProcessPoolExecutor(a.workers) as ex:
    rows = list(ex.map(job, jobs))
  md = table(rows)
  with open(os.path.join(a.out_dir, "report.md"), "w") as f:
    f.write(md + "\n")
  print(md)
  return 0


if __name__ == "__main__":
  sys.exit(main())
