"""Builds the 4-category test motion set for the safety gate from a dance clip.

Why: our policies are checked on ONE clip (dance1). Competition day brings
other music and moves, so we want standard test clips that stress different
things, built from clips we already have, with numbers that say whether the
clip itself is sane BEFORE any GPU time is spent on it.

  chain   ท่าต่อเป็นชุด   three pieces of the dance in a new order, joined by
                          1.5 s blends (chain_remix)
  fast    เปลี่ยนท่าเร็ว   two distant pieces joined by a 0.4 s blend, played
                          1.25x (fast_switch); the first 10 s at 1.5x (fast_x1_5)
  long    ท่ายาว          the dance 5 times in a row with 1.5 s blends
                          (long_dance_x5, ~106 s); + the walk clip as is if given
  push    โดนผลัก         no new clip: the gate's push scenarios on the dance
                          clip (listed in the manifest)

Each clip is written to <out_dir>/<robot>/<name>.npz (ref.npz format, usable by
the trainer and by tools/safety_check.py) and linted (see motion_tools.lint_clip).
manifest.md / manifest.json list the lint results and the commands to run next.

  .venv-tools/bin/python tools/safety/motion_set.py --robot g1_23 \\
      --train_xml runs/mjcf/g1_23_mjcf/g1_23_scene.xml --dance runs/x/ref.npz \\
      [--walk runs/y/ref.npz] --out_dir runs/motion_set

A policy tracks ONE clip, so these clips are for TRAINING test policies (or for
checking a training recipe: train it on each clip, then run the gate with the
commands in the manifest). Exit 0 = every clip passed lint (warnings allowed).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import yaml

if __name__ == "__main__":
  sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tools.safety import motion_tools as mt  # pylint: disable=wrong-import-position

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Gate scenarios worth running per category (names from tools/safety/default.yaml).
SCENARIOS = {
    "chain": "nominal,push_1x,latency_1,stage_nominal",
    "fast": "nominal,push_1x,latency_1",
    "long": "nominal,push_1x,friction_low,latency_1",
    "push": "push_1x,push_2x,stage_dr_push_1x",
}


def build(rig: mt.Rig, dance: dict, walk: dict | None) -> list:
  """[(category, name, description, clip)]"""
  out = []
  seg = lambda a, b: mt.slice_clip(rig, dance, a, b)
  total = mt.duration_s(dance)
  if total < 19.9:
    raise ValueError(f"the dance clip is {total:.1f} s; the set needs at least 20 s")
  # chain: C A B (new order of three 7 s pieces)
  a, b, c = seg(0, 7), seg(7, 14), seg(14, 20)
  out.append(("chain", "chain_remix",
              "pieces 14-20 s, 0-7 s, 7-14 s of the dance, 1.5 s blends", mt.chain(rig, [c, a, b], 1.5)))
  # fast: hard switch between distant pieces, played faster
  sw = mt.chain(rig, [seg(0, 5), seg(12, 17)], 0.4)
  out.append(("fast", "fast_switch", "pieces 0-5 s and 12-17 s, 0.4 s blend, then 1.25x",
              mt.time_scale(rig, sw, 1.25)))
  out.append(("fast", "fast_x1_5", "first 10 s of the dance at 1.5x", mt.time_scale(rig, seg(0, 10), 1.5)))
  # long
  out.append(("long", "long_dance_x5", "the dance 5 times, 1.5 s blends", mt.repeat(rig, dance, 5, 1.5)))
  if walk is not None:
    out.append(("long", "long_walk", "the walk clip as given", walk))
  return out


def main(argv=None) -> int:
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--robot", help="profile name in robots/profiles")
  p.add_argument("--profile")
  p.add_argument("--train_xml", required=True)
  p.add_argument("--dance", required=True, help="ref.npz of the dance (>= 20 s)")
  p.add_argument("--walk", help="ref.npz of a long clip (optional)")
  p.add_argument("--out_dir", required=True)
  args = p.parse_args(argv)
  path = args.profile or os.path.join(REPO, "robots", "profiles", f"{args.robot}.yaml")
  with open(path, encoding="utf-8") as f:
    prof = yaml.safe_load(f)
  nj = len(prof["joints"])
  dance = mt.load_clip(args.dance, nj)
  walk = mt.load_clip(args.walk, nj) if args.walk else None
  rig = mt.Rig(args.train_xml, prof, dance["body_pos_w"].shape[1])
  robot = prof["name"]
  out_dir = os.path.join(args.out_dir, robot)
  os.makedirs(out_dir, exist_ok=True)

  base = mt.lint_clip(rig, dance, source=True)
  base_coll = base["metrics"].get("self_collision_frac", 0.0)
  rows = [{"category": "base", "name": "dance (source)", "description": args.dance, "file": args.dance,
           "lint": base}]
  ok = True
  for cat, name, desc, clip in build(rig, dance, walk):
    f = os.path.join(out_dir, f"{name}.npz")
    if clip is not walk:
      mt.save_clip(f, clip)
    else:
      f = args.walk
    lint = mt.lint_clip(rig, clip, baseline_collision_frac=base_coll, source=clip is walk,
                        baseline_min_foot_z=None if clip is walk else base['metrics']['min_foot_z_m'])
    ok &= lint["ok"]
    rows.append({"category": cat, "name": name, "description": desc, "file": f, "lint": lint})
  rows.append({"category": "push", "name": "dance + pushes", "description":
               "no new clip: push scenarios on the dance clip", "file": args.dance, "lint": None})

  # --- console + manifest -------------------------------------------------------
  def line(r):
    l = r["lint"]
    if l is None:
      return f"  [----] {r['category']:5s} {r['name']:16s} {r['description']}"
    m = l["metrics"]
    st = "FAIL" if not l["ok"] else ("WARN" if l["warns"] else "PASS")
    return (f"  [{st}] {r['category']:5s} {r['name']:16s} {m['duration_s']:6.1f} s  "
            f"jvel {m['max_joint_vel_rad_s']:4.1f}  step {m['max_body_step_m']:.3f}  "
            f"floor {m['min_foot_z_m']:.3f}  coll {m.get('self_collision_frac', 0):.1%}  "
            + "; ".join(l["fails"] + l["warns"]))
  print(f"=== motion set for {robot} ({nj} joints) ===")
  for r in rows:
    print(line(r))
  cmds = {}
  for r in rows:
    if r["category"] in SCENARIOS and r["name"] != "dance (source)":
      cmds[r["name"]] = (f"python tools/safety_check.py --robot {robot} --onnx <policy trained on {r['name']}>.onnx "
                         f"--motion {r['file']} --train_xml {args.train_xml} --scenarios {SCENARIOS[r['category']]}")
  with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump({"robot": robot, "ok": bool(ok), "clips": rows, "gate_commands": cmds}, f, indent=1, default=str)
  with open(os.path.join(out_dir, "manifest.md"), "w", encoding="utf-8") as f:
    f.write(f"# Motion set for {robot}: {'PASS' if ok else 'FAIL'}\n\n"
            "| category | clip | seconds | max joint vel rad/s | max body step m | lowest foot z m | self-collision | flags |\n"
            "|---|---|---|---|---|---|---|---|\n")
    for r in rows:
      l = r["lint"]
      if l is None:
        f.write(f"| {r['category']} | {r['name']} | - | - | - | - | - | {r['description']} |\n")
        continue
      m = l["metrics"]
      f.write(f"| {r['category']} | {r['name']} | {m['duration_s']} | {m['max_joint_vel_rad_s']:.1f} | "
              f"{m['max_body_step_m']:.3f} | {m['min_foot_z_m']:.3f} | {m.get('self_collision_frac', 0):.1%} | "
              f"{'; '.join(l['fails'] + l['warns']) or 'none'} |\n")
    f.write("\n## Gate commands (after training a policy on the clip)\n\n")
    for k, v in cmds.items():
      f.write(f"- `{v}`\n")
  print(f"\nwrote {out_dir}/manifest.md and manifest.json; {'all clips pass lint' if ok else 'SOME CLIPS FAIL LINT'}")
  return 0 if ok else 1


if __name__ == "__main__":
  raise SystemExit(main())
