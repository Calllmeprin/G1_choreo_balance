"""Does the policy really lift the foot? Survival alone does not tell: the
training terminations allow 0.25 m end-effector height error, more than the
0.22 m lift in thai_single_leg. Nominal sim rollout; foot height difference
(left - right) by forward kinematics from the measured joints, upright pelvis.

  python tools/thai_motions/check_swing.py <ref.npz> <policy.onnx> <g1_23_scene.xml>
"""
import os
import sys

import mujoco
import numpy as np
import yaml

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(REPO, "tools"))
from safety import config, sim  # pylint: disable=g-import-not-at-top


def lift_ratio(model, joints, got, ref):
  """Median achieved/wanted left-right foot height difference while the
  reference holds a foot more than 0.15 m up; None if it never does."""
  data = mujoco.MjData(model)
  qadr = [model.jnt_qposadr[model.joint(j).id] for j in joints]

  def diff(q):
    data.qpos[:] = 0
    data.qpos[2], data.qpos[3] = 0.76, 1.0
    data.qpos[qadr] = q
    mujoco.mj_kinematics(model, data)
    return data.site("left_foot").xpos[2] - data.site("right_foot").xpos[2]

  want = np.array([diff(q) for q in ref])
  hold = np.abs(want) > 0.15
  if not hold.any():
    return None
  return float(np.median(np.array([diff(q) for q in got[hold]]) / want[hold]))


def main():
  ref, onnx, xml = sys.argv[1:4]
  with open(os.path.join(REPO, "robots", "profiles", "g1_23.yaml"), encoding="utf-8") as f:
    prof = yaml.safe_load(f)
  cfg = config.load_config([], [], profile="ness")
  session = sim.make_session(onnx)
  assets = sim.Assets(profile=prof, train_xml=xml, official_xml=None,
                      motion=sim.load_motion(ref, len(prof["joints"])), onnx_path=onnx,
                      obs_terms=sim.pick_obs_terms(prof, int(session.get_inputs()[0].shape[1])),
                      train_body_names=sim.train_body_names(xml))
  log = sim.rollout(assets, cfg, "nominal", cfg["scenarios"]["nominal"], 0, session)

  model = mujoco.MjModel.from_xml_path(xml)
  per_ctrl = int(round(log.ctrl_dt / log.sim_dt))
  got = np.array(log.q[::per_ctrl])
  med = lift_ratio(model, prof["joints"], got, assets.motion["joint_pos"][:len(got)])
  print(f"fell={log.fell} {log.fall_reason}; lift achieved (median over raised-foot frames):"
        f" {'no raised-foot frames' if med is None else round(med, 2)} (1.0 = full lift)")


if __name__ == "__main__":
  main()
