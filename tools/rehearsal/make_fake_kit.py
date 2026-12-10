"""Materialize the FAKE day-15 starter kit (rehearsal) into a folder.

  python tools/rehearsal/make_fake_kit.py --out ~/fake_kit_15dec \
      [--unitree ~/src/unitree_assets/unitree_mujoco/unitree_robots]

Copies tools/rehearsal/fake_kit/ (README, specs, eval scripts) and Unitree's
official G1 23-DoF + R1 MJCFs (BSD-3, unmodified, ~40 MB of meshes: kept out
of this public repo, copied from the local unitree_mujoco checkout). stdlib only.
"""

from __future__ import annotations

import argparse
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", required=True)
  ap.add_argument("--unitree", default=os.path.expanduser(
      "~/src/unitree_assets/unitree_mujoco/unitree_robots"))
  a = ap.parse_args()
  out = os.path.expanduser(a.out)
  if os.path.exists(out):
    raise SystemExit(f"{out} exists; remove it first (the kit is regenerated, never edited)")
  shutil.copytree(os.path.join(HERE, "fake_kit"), out,
                  ignore=shutil.ignore_patterns("__pycache__"))
  g1 = os.path.join(out, "robots", "g1_23dof")
  os.makedirs(g1)
  for f in ["g1_23dof.xml", "scene_23dof.xml"]:
    shutil.copy(os.path.join(a.unitree, "g1", f), g1)
  shutil.copytree(os.path.join(a.unitree, "g1", "meshes"), os.path.join(g1, "meshes"))
  shutil.copytree(os.path.join(a.unitree, "r1"), os.path.join(out, "robots", "r1"))
  lic = os.path.join(os.path.dirname(a.unitree), "LICENSE")
  if os.path.exists(lic):
    shutil.copy(lic, os.path.join(out, "robots", "LICENSE_unitree_mujoco_BSD-3.txt"))
  print(f"fake kit -> {out}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
