"""Build the 4-category test-motion set (tools/testset/testset.yaml) on disk.

  # CSVs + lint + seams + push times (numpy/scipy/pyyaml; MuJoCo for clean)
  python tools/testset/build_testset.py --robot g1_23 --out ~/clips/testset/g1_23

  # + ref.npz per case (Playground csv_to_npz, CPU is fine: set JAX_PLATFORMS=cpu)
  JAX_PLATFORMS=cpu ~/mujoco_playground/.venv/bin/python \
      tools/testset/build_testset.py --robot g1_23 --out ~/clips/testset/g1_23 --npz

Per case <out>/<id>/:
  motion.csv            G1-29 layout (36 cols); --npz maps it to --robot
  motion.seams.json     routines only (chain_clips sidecar)
  ref.csv, ref.npz      --npz only (pipeline/prep_motion.py, --force: the set
                        contains hard parts on purpose)
  case.json             spec + lint + clean report summary + resolved pushes
<out>/manifest.json     all cases, for run_testset.py

For a G1-23 / R1 ref.npz the Playground must know that robot (G1_VARIANT on
branch ness-g23): run with PYTHONPATH=~/mujoco_playground-g23 and
MUJOCO_PLAYGROUND_LOCAL_DIR=~/mujoco_playground/.local (see project notes).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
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

CATEGORIES = ("sequences", "transitions", "continuous", "balance")

# Push direction -> world-frame velocity kick at scale 1 (the edge of the
# training PushRobotResetter range: 0.5 m/s linear, 0.78 rad/s yaw).
# NOTE world frame: "fwd" is +x of the WORLD, not of the robot's heading.
PUSH_DIRS = {
    "fwd": [0.5, 0, 0, 0, 0, 0], "back": [-0.5, 0, 0, 0, 0, 0],
    "left": [0, 0.5, 0, 0, 0, 0], "right": [0, -0.5, 0, 0, 0, 0],
    "yaw": [0, 0, 0, 0, 0, 0.78],
}


def _expand(c: dict, clips_root: str | None) -> dict:
  c = dict(c)
  if clips_root and c["csv"].startswith("~/"):
    c["csv"] = os.path.join(clips_root, c["csv"][2:])
  return c


def build_case(case: dict, by_id: dict, clips_root: str | None
               ) -> tuple[np.ndarray, dict | None]:
  """Returns (G1-29 motion at 30 fps, seams sidecar or None)."""
  if case.get("routine_from"):
    case = {**by_id[case["routine_from"]], **{k: v for k, v in case.items()
                                                if k != "routine_from"}}
  if case["kind"] == "routine":
    r = copy.deepcopy(case["routine"])
    r["clips"] = [_expand(c, clips_root) for c in r["clips"]]
    r.setdefault("csv_robot", "g1_29")
    return chain_clips.build(r, REPO)
  if case["kind"] == "slice":
    c = _expand(case["clip"], clips_root)
    raw = np.loadtxt(os.path.expanduser(c["csv"]), delimiter=",", ndmin=2)
    fps = float(c.get("fps", 30))
    m = prep_motion.slice_clip(raw, fps, float(c.get("start_s", 0)),
                               c.get("end_s"))
    if fps != 30:
      m = chain_clips.resample(m, fps, 1.0, 30.0)
    return m, None
  raise ValueError(f"{case['id']}: unknown kind {case['kind']}")


def resolve_pushes(case: dict, motion: np.ndarray, side: dict | None,
                   fps: float = 30.0) -> list[list[float]]:
  """case['pushes'] -> push_schedule rows [t, vx, vy, vz, wr, wp, wy]."""
  out = []
  for p in case.get("pushes", []):
    dv = np.asarray(PUSH_DIRS[p.get("dir", "fwd")], float) * float(p.get("scale", 1.0))
    at = p["at"]
    if at == "seams":
      if not side:
        raise ValueError(f"{case['id']}: pushes at seams need a routine")
      times = list(side["seams_s"])
    elif at == "fastest":
      qd = np.abs(np.diff(motion[:, 7:], axis=0)).max(axis=1) * fps
      times = [float(np.argmax(qd) + 1) / fps]
    else:
      times = [float(at)]
    out += [[round(t, 3)] + dv.tolist() for t in times]
  return sorted(out)


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--spec", default=os.path.join(HERE, "testset.yaml"))
  ap.add_argument("--out", required=True)
  ap.add_argument("--robot", default="g1_29", help="robot of the ref.npz (--npz)")
  ap.add_argument("--cases", help="comma list of case ids (default all)")
  ap.add_argument("--clips_root", help="replaces ~/ in clip paths")
  ap.add_argument("--npz", action="store_true", help="also write ref.npz (Playground)")
  ap.add_argument("--no_clean", action="store_true", help="skip `clean:` steps")
  a = ap.parse_args(argv)

  with open(a.spec) as f:
    spec = yaml.safe_load(f)
  cases = spec["cases"]
  by_id = {c["id"]: c for c in cases}
  want = set(a.cases.split(",")) if a.cases else None
  out_root = os.path.abspath(os.path.expanduser(a.out))
  manifest = {"spec": os.path.abspath(a.spec), "robot": a.robot, "cases": []}
  dflt = spec.get("defaults", {})

  for case in cases:
    if want and case["id"] not in want:
      continue
    if case["category"] not in CATEGORIES:
      raise ValueError(f"{case['id']}: category must be one of {CATEGORIES}")
    d = os.path.join(out_root, case["id"])
    os.makedirs(d, exist_ok=True)
    motion, side = build_case(case, by_id, a.clips_root)
    info = {"id": case["id"], "category": case["category"],
            "note": case.get("note", ""), "dir": d}

    if case.get("clean") and not a.no_clean:
      # Clean on the G1-29 source (MuJoCo needed for slide).
      from tools.motion_clean import clean_motion as cm  # pylint: disable=import-outside-toplevel
      from robots import robot_config  # pylint: disable=import-outside-toplevel
      model = cm.Model(robot_config.load("g1_29"), None)
      motion, crep = cm.clean(motion, 30.0, model, cm.Thresholds(),
                              case["clean"].split(","))
      info["clean"] = {"fixes": crep["fixes"],
                       "flags_before": sorted(crep["before"]["flags"]),
                       "flags_after": sorted(crep["after"]["flags"]),
                       "hard_flags_after": crep["after"]["hard_flags"]}

    csv = os.path.join(d, "motion.csv")
    np.savetxt(csv, motion, delimiter=",", fmt="%.6f")
    if side:
      with open(os.path.join(d, "motion.seams.json"), "w") as f:
        json.dump(side, f, indent=1)
      info["seams_s"] = side["seams_s"]
    lint = prep_motion.lint_clip(motion, 30.0, 1.0)
    info["duration_s"] = lint["duration_s"]
    info["lint_flags"] = {k: v[:5] for k, v in lint["flags"].items()}
    info["push_schedule"] = resolve_pushes(case, motion, side)
    info["scenarios"] = case.get("scenarios", dflt.get("scenarios", ["nominal"]))

    if a.npz:
      rc = prep_motion.main([f"--input_csv={csv}", f"--out_dir={d}",
                             f"--robot={a.robot}", "--force"])
      info["npz"] = os.path.join(d, "ref.npz") if rc == 0 else None
    with open(os.path.join(d, "case.json"), "w") as f:
      json.dump(info, f, indent=1)
    manifest["cases"].append(info)
    print(f"{case['category']:12s} {case['id']:22s} {info['duration_s']:7.1f} s"
          f"  seams {len(info.get('seams_s', []))}  pushes {len(info['push_schedule'])}"
          f"  lint {','.join(info['lint_flags']) or 'ok'}"
          f"{'  npz' if info.get('npz') else ''}")

  with open(os.path.join(out_root, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=1)
  print(f"wrote {out_root}/manifest.json ({len(manifest['cases'])} cases)")
  return 0


if __name__ == "__main__":
  sys.exit(main())
