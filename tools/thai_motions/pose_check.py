"""Does the policy perform the foot motion, not just survive? CPU rollout, then FK.

Compares the left-minus-right foot vector (root frame) with the reference on the
frames where the reference moves it more than min_move (default 5 cm) from the standing pose.
usage: pose_check.py <ref.npz> <policy.onnx> <scene.xml> [min_move_m]
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from safety import config, sim  # noqa: E402


def score(got, want, min_move=0.05):
  """(active frames, median error m, share of the wanted displacement reached)."""
  d_want, d_got = want - want[0], got - want[0]
  size = np.linalg.norm(d_want, axis=1)
  on = size > min_move
  if not on.any():
    return 0, 0.0, float("nan")
  reach = (d_got[on] * d_want[on]).sum(1) / size[on] ** 2
  return int(on.sum()), float(np.median(np.linalg.norm(got - want, axis=1)[on])), float(np.median(reach))


def main(ref, onnx, xml, min_move="0.05"):
  prof = yaml.safe_load(open(ROOT / "robots/profiles/g1_23.yaml"))
  cfg = config.load_config([], [], profile="ness")
  spec = Path(ref).parent / "obs_spec_train.json"  # KIT_SPEC run: give policy_train_layout.onnx
  s = sim.make_session(onnx)
  terms = (sim.obs_terms_from_train_spec(str(spec), 23) if spec.exists()
           else sim.pick_obs_terms(prof, int(s.get_inputs()[0].shape[1])))
  a = sim.Assets(profile=prof, train_xml=xml, official_xml=None, motion=sim.load_motion(ref, 23),
                 onnx_path=onnx, obs_terms=terms,
                 train_body_names=sim.train_body_names(xml))
  log = sim.rollout(a, cfg, "nominal", cfg["scenarios"]["nominal"], 0, s)
  m = mujoco.MjModel.from_xml_path(xml)
  d = mujoco.MjData(m)
  adr = [m.jnt_qposadr[m.joint(j if isinstance(j, str) else j["name"]).id] for j in prof["joints"]]

  def rel(q):
    d.qpos[:] = 0
    d.qpos[2], d.qpos[3] = 0.76, 1
    d.qpos[adr] = q
    mujoco.mj_kinematics(m, d)
    return d.site("left_foot").xpos - d.site("right_foot").xpos

  got = np.array([rel(q) for q in log.q[::4]])
  want = np.array([rel(q) for q in a.motion["joint_pos"][:len(got)]])
  n, err, reach = score(got, want, float(min_move))
  print(f"fell={log.fell} active_frames={n} median_err_cm={err * 100:.1f} reach={reach:.2f}")


if __name__ == "__main__":
  w = np.zeros((4, 3))
  w[2:, 0] = 0.2  # self-check: perfect tracking reaches 1, standing still reaches 0
  assert score(w, w)[2] == 1.0 and score(np.zeros((4, 3)), w)[2] == 0.0
  main(*sys.argv[1:5])
