"""FAKE organizer submission checker (rehearsal, written by our team 11 Dec).

  python eval/check_submission.py --spec spec/io_spec_v1_g1_23_beyondmimic.json --dir submission/

Checks the submission folder against the spec's "submission" block. All
rules are GUESSES of what organizers check:
  files present, nothing else / no external ONNX data, size, onnx.checker,
  opset <= opset_max, tensor names / dtypes / shapes (fixed 1 or dynamic
  batch), random + zero input runs, finite, deterministic, CPU latency,
  motion.npz keys / fps / joint names / finite.
Prints PASS/FAIL per rule, exit 1 on any FAIL. Needs numpy, onnx, onnxruntime.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort

FAILS = []


def rule(ok: bool, name: str, detail: str = "") -> None:
  print(f"{'PASS' if ok else 'FAIL'}  {name:34} {detail}")
  if not ok:
    FAILS.append(name)


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--spec", required=True)
  ap.add_argument("--dir", required=True)
  a = ap.parse_args()
  spec = json.load(open(a.spec))
  sub = spec["submission"]
  files = sorted(os.listdir(a.dir))
  rule(files == sorted(sub["files"]), "files", f"have {files}, want {sorted(sub['files'])}")
  path = os.path.join(a.dir, "policy.onnx")
  if not os.path.exists(path):
    rule(False, "policy.onnx exists")
    return 1
  mb = os.path.getsize(path) / 1e6
  rule(mb <= sub["max_file_mb"], "size", f"{mb:.2f} MB <= {sub['max_file_mb']}")

  m = onnx.load(path, load_external_data=False)
  ext = [t.name for t in m.graph.initializer if t.data_location == onnx.TensorProto.EXTERNAL]
  rule(not ext, "single file (no external data)", f"{len(ext)} external tensors")
  try:
    onnx.checker.check_model(path, full_check=True)
    rule(True, "onnx.checker full_check")
  except Exception as e:  # pylint: disable=broad-except
    rule(False, "onnx.checker full_check", str(e)[:200])
  opset = max((o.version for o in m.opset_import if o.domain in ("", "ai.onnx")), default=-1)
  rule(opset <= sub["opset_max"], "opset", f"{opset} <= {sub['opset_max']}")

  def dims(vi):
    return [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?")
            for d in vi.type.tensor_type.shape.dim]

  ins, outs = list(m.graph.input), list(m.graph.output)
  init_names = {t.name for t in m.graph.initializer}
  ins = [i for i in ins if i.name not in init_names]
  o_spec, a_spec = spec["observation"], spec["action"]
  rule(len(ins) == 1 and ins[0].name == o_spec["tensor_name"], "input name",
       f"{[i.name for i in ins]} want ['{o_spec['tensor_name']}']")
  rule(any(o.name == a_spec["tensor_name"] for o in outs), "output name",
       f"{[o.name for o in outs]} want '{a_spec['tensor_name']}'")
  f32 = onnx.TensorProto.FLOAT
  rule(all(i.type.tensor_type.elem_type == f32 for i in ins), "input dtype float32")
  rule(all(o.type.tensor_type.elem_type == f32 for o in outs), "output dtype float32")
  w_in, w_out = o_spec["shape"][1], a_spec["shape"][1]
  if ins:
    di = dims(ins[0])
    want_dyn = sub["batch"] == "dynamic"
    batch_ok = (isinstance(di[0], str)) if want_dyn else di[0] == 1
    rule(len(di) == 2 and di[1] == w_in and batch_ok, "input shape",
         f"{di}, want [{'<dynamic>' if want_dyn else 1}, {w_in}]")
  out = next((o for o in outs if o.name == a_spec["tensor_name"]), None)
  if out is not None:
    rule(dims(out)[-1] == w_out, "output shape", f"{dims(out)}, want [.., {w_out}]")

  try:
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    xs = [np.zeros((1, w_in), np.float32), rng.normal(0, 1, (1, w_in)).astype(np.float32)]
    if sub["batch"] == "dynamic":
      xs.append(rng.normal(0, 1, (4, w_in)).astype(np.float32))
    for x in xs:
      y = s.run([a_spec["tensor_name"]], {o_spec["tensor_name"]: x})[0]
      rule(y.shape == (x.shape[0], w_out) and np.all(np.isfinite(y)), f"run batch={x.shape[0]}",
           f"out {y.shape}, finite={bool(np.all(np.isfinite(y)))}")
    y1 = s.run(None, {o_spec["tensor_name"]: xs[1]})[0]
    y2 = s.run(None, {o_spec["tensor_name"]: xs[1]})[0]
    rule(np.array_equal(y1, y2), "deterministic")
    ts = []
    for _ in range(500):
      t0 = time.perf_counter(); s.run(None, {o_spec["tensor_name"]: xs[1]}); ts.append(time.perf_counter() - t0)
    p99 = 1000 * float(np.percentile(ts, 99))
    rule(p99 <= sub["max_inference_ms_cpu"], "cpu latency p99", f"{p99:.3f} ms <= {sub['max_inference_ms_cpu']}")
  except Exception as e:  # pylint: disable=broad-except
    rule(False, "onnxruntime session", str(e)[:300])

  mp = os.path.join(a.dir, "motion.npz")
  if "motion.npz" in sub["files"]:
    try:
      mo = np.load(mp, allow_pickle=False)
      need = ["fps", "joint_names", "joint_pos", "joint_vel", "root_pos_w", "root_quat_w",
              "anchor_pos_w", "anchor_quat_w"]
      rule(all(k in mo.files for k in need), "motion keys", f"missing {[k for k in need if k not in mo.files]}")
      rule(abs(float(mo["fps"]) - spec["control"]["policy_hz"]) < 1e-6, "motion fps", str(float(mo["fps"])))
      names = [str(n) for n in mo["joint_names"]]
      rule(set(spec["robot"]["actuated_joints"]) <= set(names), "motion joints cover robot")
      rule(all(np.all(np.isfinite(mo[k])) for k in need[2:]), "motion finite")
      rule(mo["joint_pos"].shape[0] >= 50, "motion length", f"{mo['joint_pos'].shape[0]} frames")
    except Exception as e:  # pylint: disable=broad-except
      rule(False, "motion.npz readable", str(e)[:200])

  print(f"\n== SUBMISSION {'FAIL' if FAILS else 'PASS'}" + (f": {FAILS}" if FAILS else ""))
  return 1 if FAILS else 0


if __name__ == "__main__":
  sys.exit(main())
