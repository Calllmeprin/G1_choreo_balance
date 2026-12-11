"""Our run's ref.npz -> the kit's motion.npz (rehearsal glue for the FAKE kit format).

  python tools/rehearsal/ref_to_kit_motion.py --ref runs/<run>/ref.npz \
      --robot g1_23 --out submission/motion.npz [--anchor torso_link]

ref.npz stores body poses by our TRAINING model's body index (body id - 1);
the body names come from the exported training MJCF (tools/sim2sim), passed
with --train_xml, so the anchor/root are picked by NAME, not by a hard-coded
index. On 15 Dec rewrite only the key names / quaternion order to the real
format; the lookup by name stays.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--ref", required=True)
  ap.add_argument("--robot", required=True)
  ap.add_argument("--train_xml", required=True, help="training scene MJCF (tools/sim2sim/export_mjcf.py)")
  ap.add_argument("--out", required=True)
  ap.add_argument("--anchor", default="torso_link")
  ap.add_argument("--root", default="pelvis")
  a = ap.parse_args()
  import mujoco  # pylint: disable=g-import-not-at-top
  from robots import robot_config  # pylint: disable=g-import-not-at-top
  cfg = robot_config.load(a.robot)
  names = list(cfg.joint_names)
  model = mujoco.MjModel.from_xml_path(a.train_xml)
  r = np.load(a.ref)
  bi = lambda n: model.body(n).id - 1          # ref.npz drops the world body
  nb = r["body_pos_w"].shape[1]
  # The exported scene adds non-robot bodies (e.g. 'terrain') AFTER the robot,
  # so ref.npz (robot bodies only) is shorter; the robot's indices still match.
  robot_bodies = [model.body(i).name for i in range(1, nb + 1)]
  assert a.anchor in robot_bodies and a.root in robot_bodies, (
      f"{a.anchor}/{a.root} not among the first {nb} bodies of {a.train_xml}: wrong --train_xml?")
  assert r["joint_pos"].shape[1] == len(names), (r["joint_pos"].shape, len(names))
  np.savez(a.out, fps=np.float64(r["fps"][0]), joint_names=np.array(names),
           joint_pos=r["joint_pos"], joint_vel=r["joint_vel"],
           root_pos_w=r["body_pos_w"][:, bi(a.root)], root_quat_w=r["body_quat_w"][:, bi(a.root)],
           anchor_pos_w=r["body_pos_w"][:, bi(a.anchor)], anchor_quat_w=r["body_quat_w"][:, bi(a.anchor)])
  print(f"{a.out}: {r['joint_pos'].shape[0]} frames @ {float(r['fps'][0])} Hz, {len(names)} joints")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
