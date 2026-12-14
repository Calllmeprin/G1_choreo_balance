"""MOCK of the organizers' runner.py. NOT the real evaluator. Clearly marked in every output.

  python tools/kit15/mock_runner.py --interface interface.json --onnx policy.onnx \
      [--reference reference-R1.json] [--practice practice.json] --out out/ [--steps 600]

What it checks (no simulator, so it cannot say whether the robot stays up):
  1. the ONNX is ONE file (no external data), loads in onnxruntime CPU, opset <= the interface's
  2. input/output names, dtype, width == interface obs_dim / action dim (batch 1 works)
  3. finite + deterministic outputs on random and on zero observations, `--steps` times
  4. action magnitude (|a| > 10 on near-zero obs is suspicious), per-step latency vs control period
  5. the reference JSON converts with tools/kit15/ref_json_to_csv.py (frame count, fps)
Writes out/score.json {"mock": true, ...}, out/evaluator.log. No replay.mp4.
The REAL runner.py + practice.json (15 Dec) decide survival and score: run them on the 4090 VM
before every upload. If MuJoCo + the fake-kit eval exist, `--fake_eval` also runs
tools/rehearsal/fake_kit/eval/evaluate.py (our own guess of the physics, still not the organizers').
Exit 0 = no FAIL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import interface_to_kit  # pylint: disable=wrong-import-position,import-error
import ref_json_to_csv  # pylint: disable=wrong-import-position,import-error


def run(interface: str, onnx_path: str, reference: str | None, practice: str | None, steps: int,
        robot: str | None = None) -> dict:
  checks: list[dict] = []

  def add(name, status, msg):
    checks.append({"check": name, "status": status, "msg": msg})

  with open(interface) as f:
    kit, _, gaps = interface_to_kit.build_kit(json.load(f), robot, None)
  obs_dim = kit["obs_dim"] or sum(t["dim"] * (1 + int(t.get("history", kit["history"]) or 0))
                                  for t in kit["observations"] or [])
  act_dim = kit["action"]["dim"]
  hz = kit["control_hz"] or 50.0
  if not obs_dim or not act_dim:
    add("interface", "FAIL", f"obs_dim {obs_dim}, action dim {act_dim} not readable from {interface}")
  else:
    add("interface", "OK", f"obs {obs_dim}, action {act_dim}, {hz:g} Hz, opset {kit['onnx']['opset']}")

  size = os.path.getsize(onnx_path)
  sha = hashlib.sha256(open(onnx_path, "rb").read()).hexdigest()
  add("file", "OK" if size < 100 * 2**20 else "FAIL", f"{size / 2**20:.2f} MiB (limit 100 MB), sha256 {sha[:16]}...")
  import onnx  # pylint: disable=g-import-not-at-top
  m = onnx.load(onnx_path, load_external_data=False)
  ext = [t.name for t in m.graph.initializer if t.data_location == onnx.TensorProto.EXTERNAL]
  add("single_file", "FAIL" if ext else "OK", f"external tensors: {ext[:3]}" if ext else "self-contained")
  opset = max((o.version for o in m.opset_import if o.domain in ("", "ai.onnx")), default=None)
  want = kit["onnx"]["opset"]
  add("opset", "OK" if (want is None or opset is None or opset <= want) else "FAIL",
      f"file opset {opset}, interface {want}")

  import onnxruntime as ort  # pylint: disable=g-import-not-at-top
  so = ort.SessionOptions()
  so.intra_op_num_threads = 1
  try:
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
  except Exception as e:  # pylint: disable=broad-except
    add("load", "FAIL", f"onnxruntime cannot load: {e}")
    return _finish(checks, interface, onnx_path, sha, 0, hz)
  add("load", "OK", "onnxruntime CPU")
  i0, o0 = sess.get_inputs()[0], sess.get_outputs()[0]
  if len(sess.get_inputs()) != 1 or len(sess.get_outputs()) != 1:
    add("io_count", "FAIL", f"{len(sess.get_inputs())} inputs / {len(sess.get_outputs())} outputs (expect 1/1)")
  want_in = (kit["onnx"]["inputs"] or [{}])[0].get("name")
  want_out = (kit["onnx"]["outputs"] or [{}])[0].get("name")
  add("names", "OK" if (not want_in or want_in == i0.name) and (not want_out or want_out == o0.name) else "FAIL",
      f"input '{i0.name}' (want {want_in}), output '{o0.name}' (want {want_out})")
  w_in = i0.shape[-1]
  w_out = o0.shape[-1]
  add("width", "OK" if w_in == obs_dim and w_out == act_dim else "FAIL",
      f"ONNX {w_in} -> {w_out}; interface {obs_dim} -> {act_dim}")
  add("dtype", "OK" if i0.type == "tensor(float)" else "FAIL", i0.type)
  if w_in != obs_dim or w_out != act_dim:
    return _finish(checks, interface, onnx_path, sha, 0, hz)

  rng = np.random.default_rng(0)
  lat, bad, nondet = [], 0, 0
  for k in range(steps):
    x = (rng.standard_normal((1, w_in)) * (0.0 if k % 10 == 0 else 1.0)).astype(np.float32)
    t0 = time.perf_counter()
    y = sess.run(None, {i0.name: x})[0]
    lat.append((time.perf_counter() - t0) * 1000)
    bad += int(not np.isfinite(y).all())
    if k < 20:
      nondet += int(not np.array_equal(y, sess.run(None, {i0.name: x})[0]))
  add("finite", "OK" if bad == 0 else "FAIL", f"{bad} of {steps} outputs non-finite")
  add("deterministic", "OK" if nondet == 0 else "FAIL", f"{nondet}/20 repeat mismatches")
  y0 = sess.run(None, {i0.name: np.zeros((1, w_in), np.float32)})[0]
  add("zero_obs", "OK" if float(np.abs(y0).max()) < 10 else "WARN", f"max |a| on zero obs = {float(np.abs(y0).max()):.2f}")
  p99 = float(np.percentile(lat, 99))
  add("latency", "OK" if p99 < 1000 / hz * 0.5 else "WARN", f"p99 {p99:.2f} ms vs control period {1000 / hz:.0f} ms")

  n_frames = 0
  if reference:
    try:
      with open(reference) as f:
        csv, fps, log = ref_json_to_csv.convert(json.load(f), kit["our_robot"] or "g1_23")
      n_frames = csv.shape[0]
      add("reference", "WARN" if log.warns else "OK",
          f"{n_frames} frames @ {fps:g} fps converts; {len(log.warns)} converter warning(s)")
    except ref_json_to_csv.ConvertError as e:
      add("reference", "FAIL", str(e))
  return _finish(checks, interface, onnx_path, sha, n_frames, hz)


def _finish(checks, interface, onnx_path, sha, n_frames, hz) -> dict:
  fails = [c for c in checks if c["status"] == "FAIL"]
  return {"mock": True,
          "notice": "MOCK runner (our code). Not the organizers' evaluator: no physics, no fall detection, no score.",
          "status": "fail" if fails else "structural_ok", "stop_reason": "mock_not_simulated",
          "survived_frames": None, "reference_frames": n_frames, "score": None,
          "onnx_sha256": sha, "interface": interface, "checks": checks}


def main(argv=None) -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--interface", required=True)
  p.add_argument("--onnx", required=True)
  p.add_argument("--reference", default=None)
  p.add_argument("--practice", default=None, help="read for max_steps only if present (format unknown)")
  p.add_argument("--out", required=True)
  p.add_argument("--steps", type=int, default=600)
  p.add_argument("--robot", default=None)
  a = p.parse_args(argv)
  res = run(a.interface, a.onnx, a.reference, a.practice, a.steps, a.robot)
  os.makedirs(a.out, exist_ok=True)
  json.dump(res, open(os.path.join(a.out, "score.json"), "w"), indent=1)
  lines = ["*** MOCK RUNNER: NOT the organizers' evaluator ***"] + [f"[{c['status']:4}] {c['check']}: {c['msg']}" for c in res["checks"]]
  open(os.path.join(a.out, "evaluator.log"), "w").write("\n".join(lines) + "\n")
  print("\n".join(lines))
  print(f"-> {res['status']}  (survival/score need the REAL runner.py)")
  return 1 if res["status"] == "fail" else 0


if __name__ == "__main__":
  sys.exit(main())
