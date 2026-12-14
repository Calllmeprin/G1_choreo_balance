"""Writes a MOCK of the 15 Dec kit (every value is OUR GUESS, not organizer data).

  python tools/kit15/make_mock_kit.py --out /tmp/mock_kit [--variant phase80|flat]

Files: interface.json (80 inputs, 23 actions, opset 18: the only numbers the 14 Dec
briefing gave), reference-R1.json (600 frames @30 fps synthetic dance, layout A),
practice.json, policy_random.onnx (random MLP 80->23, opset 18). The term list
behind the 80 is a GUESS: 75 = ang_vel 3 + gravity 3 + joint_pos 23 + joint_vel 23
+ last_action 23, plus 5 for the dance (here: motion_phase sin/cos 2 + command 3).
Variant `flat` writes the same interface with different key names, to test the parser.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from robots import robot_config  # pylint: disable=wrong-import-position

TERMS = [("base_ang_vel", 3), ("projected_gravity", 3), ("joint_pos", 23), ("joint_vel", 23),
         ("last_action", 23), ("motion_phase", 2), ("velocity_command", 3)]


def interface(variant: str, names: list[str], default: list[float]) -> dict:
  if variant == "flat":   # other key names / nesting on purpose
    return {"schema": "mock-flat", "platform": "Unitree G1 (23 DoF)", "policy_hz": 50,
            "observation_space": {"total": 80, "layout": {n: d for n, d in TERMS}},
            "action_space": {"num_actions": 23, "action_scale": 0.25, "mode": "scaled position offset"},
            "dof_names": names, "default_joint_positions": dict(zip(names, default)),
            "onnx": {"opset_version": 18, "input_name": "obs", "output_name": "actions"}}
  return {"_MOCK": "our guess, not organizer data", "robot": {"name": "unitree_g1_23dof", "actuated_joints": names,
          "default_joint_pos": dict(zip(names, default))},
          "control": {"policy_hz": 50},
          "observation": {"tensor_name": "obs", "shape": [1, 80], "terms": [{"name": n, "dim": d} for n, d in TERMS],
                          "history": {"length": 1}},
          "action": {"tensor_name": "actions", "shape": [1, 23], "type": "position_offset", "scale": 0.25},
          "onnx": {"opset": 18, "input_name": "obs", "output_name": "actions"}}


def reference(names: list[str], default: list[float], frames=600, fps=30.0) -> dict:
  t = np.arange(frames) / fps
  jp = np.tile(np.asarray(default), (frames, 1))
  for j in range(len(names)):
    if "shoulder" in names[j] or "elbow" in names[j]:
      jp[:, j] += 0.5 * np.sin(2 * np.pi * 0.5 * t + j)
  return {"_MOCK": "synthetic, not organizer data", "fps": fps, "joint_names": names,
          "frames": [{"t": float(t[i]), "root_pos": [0.0, 0.0, 0.79], "root_quat": [1.0, 0.0, 0.0, 0.0],
                      "joint_pos": [float(x) for x in jp[i]]} for i in range(frames)]}


def random_onnx(path: str, n_in=80, n_out=23, opset=18):
  import onnx  # pylint: disable=g-import-not-at-top
  from onnx import TensorProto, helper, numpy_helper
  rng = np.random.default_rng(0)
  w = (rng.standard_normal((n_in, n_out)) * 0.01).astype(np.float32)
  b = np.zeros(n_out, np.float32)
  g = helper.make_graph(
      [helper.make_node("Gemm", ["obs", "W", "B"], ["actions"])], "mock_policy",
      [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", n_in])],
      [helper.make_tensor_value_info("actions", TensorProto.FLOAT, ["batch", n_out])],
      [numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B")])
  m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
  m.ir_version = 9
  onnx.checker.check_model(m)
  onnx.save(m, path)


def main(argv=None) -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--out", required=True)
  p.add_argument("--variant", default="phase80", choices=["phase80", "flat"])
  a = p.parse_args(argv)
  r = robot_config.load("g1_23")
  names, default = list(r.joint_names), [float(x) for x in r.default_joint_pos]
  os.makedirs(a.out, exist_ok=True)
  json.dump(interface(a.variant, names, default), open(os.path.join(a.out, "interface.json"), "w"), indent=1)
  json.dump(reference(names, default), open(os.path.join(a.out, "reference-R1.json"), "w"))
  json.dump({"_MOCK": True, "reference": "reference-R1.json", "max_steps": 600, "seed": 0,
             "push": {"enabled": False}}, open(os.path.join(a.out, "practice.json"), "w"), indent=1)
  random_onnx(os.path.join(a.out, "policy_random.onnx"))
  print(f"MOCK kit written to {a.out}  (NOT organizer data)")
  return 0


if __name__ == "__main__":
  sys.exit(main())
