"""Save the exact training model of a robot as a standalone MJCF folder.

  PYTHONPATH=~/mujoco_playground-g23 MUJOCO_PLAYGROUND_LOCAL_DIR=~/mujoco_playground/.local \
  CUDA_VISIBLE_DEVICES= ~/mujoco_playground/.venv/bin/python tools/sim2sim/export_mjcf.py \
      --robot g1_23 --out_dir /tmp/g1_23_mjcf

Writes <robot>_scene.xml (Playground g1_scene_spec(): ground, collisions, PD
actuators named after joints, IMU sensors, solver options, init_state key)
and assets/ with every mesh it references, then reloads it and checks it
equals the in-memory training model. Pair with run_onnx_in_mujoco.py.
"""
import argparse
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from robots import robot_config  # pylint: disable=wrong-import-position


def main() -> int:
  p = argparse.ArgumentParser()
  p.add_argument("--robot", required=True)
  p.add_argument("--out_dir", required=True)
  a = p.parse_args()
  cfg = robot_config.load(a.robot)
  robot_config.apply_playground_env(cfg)
  import mujoco  # pylint: disable=g-import-not-at-top
  from mujoco_playground.robots.g1.sim import scene  # pylint: disable=g-import-not-at-top
  spec = scene.g1_scene_spec()
  src_dir = os.path.join(spec.modelfiledir, spec.compiler.meshdir or "")
  ref = spec.compile()
  spec.compiler.meshdir = "assets"
  os.makedirs(os.path.join(a.out_dir, "assets"), exist_ok=True)
  for m in spec.meshes:
    shutil.copy(os.path.join(src_dir, m.file), os.path.join(a.out_dir, "assets", os.path.basename(m.file)))
    m.file = os.path.basename(m.file)
  spec.modelfiledir = os.path.abspath(a.out_dir) + os.sep  # to_xml() recompiles
  xml = os.path.join(a.out_dir, f"{cfg.name}_scene.xml")
  with open(xml, "w") as f:
    f.write(spec.to_xml())
  got = mujoco.MjModel.from_xml_path(xml)
  bad = [k for k in ("body_mass", "body_inertia", "jnt_range", "dof_armature", "actuator_gainprm",
                     "actuator_biasprm", "actuator_forcerange", "geom_size", "geom_friction", "key_qpos")
         if not np.allclose(getattr(ref, k), getattr(got, k))]
  print(f"wrote {xml} (nq {got.nq}, nu {got.nu}); mismatches: {bad or 'none'}")
  return 1 if bad else 0


if __name__ == "__main__":
  sys.exit(main())
