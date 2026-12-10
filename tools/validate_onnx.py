"""Validate an exported ONNX policy against a spec, on CPU.

Checks, in order (each prints PASS / FAIL / WARN):
  1. the file loads in onnxruntime (and passes onnx.checker if `onnx` is
     installed), and is ONE self-contained file: weights stored as external
     data (policy.onnx + policy.onnx.data, which torch.onnx/rsl_rl can produce)
     FAIL, because the deliverable is a single ONNX file. Fix with
     --write_single_file OUT.onnx.
  2. input/output count, names, dtypes and shapes match the spec
     (null or a string in the spec = dynamic dim, matches anything)
  3. a CPU forward pass on random (or --obs_npy) observations: output shape,
     finite values, deterministic (same input -> same output)
  4. latency, single CPU thread (worst case): p99 of a forward pass must be
     under the budget = onnx.max_latency_ms from the spec, else 1/control_hz
     (20 ms at 50 Hz). --realtime_s N also runs a paced 50 Hz loop for N s and
     counts missed deadlines.

Spec sources (pick one):
  --spec kit.yaml      the starter-kit file (its `onnx:` and `control_hz`)
  --robot g1_29        our robot config (default; add --no_se for 154 obs)

Examples:
  .venv-tools/bin/python tools/validate_onnx.py --onnx runs/x/export/policy.onnx
  .venv-tools/bin/python tools/validate_onnx.py --onnx policy.onnx \
      --spec robots/starter_kit_15dec.yaml --realtime_s 30 --json report.json

Needs numpy + onnxruntime (+ pyyaml for YAML specs; onnx optional).
Exit code: 0 all PASS, 1 any FAIL, 2 bad input.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from robots import robot_config  # pylint: disable=g-import-not-at-top,wrong-import-position

# onnxruntime type strings -> numpy dtype names used in specs.
_ORT_TYPES = {
    "tensor(float)": "float32", "tensor(double)": "float64",
    "tensor(float16)": "float16", "tensor(int64)": "int64",
    "tensor(int32)": "int32", "tensor(bool)": "bool",
}


def spec_from_args(spec_path: str | None, robot: str | None,
                   no_se: bool) -> dict:
  """Returns {'inputs': [...], 'outputs': [...], 'budget_ms': float, ...}."""
  if spec_path:
    kit = robot_config._read_structured(spec_path) or {}  # pylint: disable=protected-access
    onnx_sec = dict(kit.get("onnx") or {})
    if kit.get("observations") and (not onnx_sec.get("inputs")
                                    or not onnx_sec.get("outputs")):
      # Signature not written out: derive it from the obs list (robots/obs_spec.py).
      from robots import obs_spec  # pylint: disable=g-import-not-at-top
      plan = obs_spec.resolve(kit, obs_spec.robot_for_spec(kit, robot), spec_path)
      onnx_sec["inputs"] = onnx_sec.get("inputs") or [plan.onnx_input]
      onnx_sec["outputs"] = onnx_sec.get("outputs") or [plan.onnx_output]
    if not onnx_sec.get("inputs") or not onnx_sec.get("outputs"):
      raise ValueError(f"{spec_path}: onnx.inputs / onnx.outputs not filled in")
    hz = kit.get("control_hz") or 50.0
    budget = onnx_sec.get("max_latency_ms") or 1000.0 / float(hz)
    return {"source": spec_path, "inputs": onnx_sec["inputs"],
            "outputs": onnx_sec["outputs"], "control_hz": float(hz),
            "budget_ms": float(budget), "opset": onnx_sec.get("opset")}
  cfg = robot_config.load(robot)
  s = cfg.onnx_spec(not no_se)
  return {"source": cfg.path + (" (no_se)" if no_se else ""),
          "inputs": s["inputs"], "outputs": s["outputs"],
          "control_hz": s["control_hz"], "budget_ms": 1000.0 / s["control_hz"],
          "opset": None}


def _dim_ok(want, got) -> bool:
  if want is None or isinstance(want, str):
    return True                  # spec says dynamic
  if got is None or isinstance(got, str):
    return True                  # model is dynamic: accepts the spec's size
  return int(want) == int(got)


def _concrete_shape(spec_shape, model_shape) -> list[int]:
  out = []
  for w, g in zip(spec_shape, model_shape):
    if isinstance(w, int):
      out.append(w)
    elif isinstance(g, int):
      out.append(g)
    else:
      out.append(1)              # dynamic batch -> 1
  return out


class Results:
  def __init__(self):
    self.rows: list[dict] = []

  def add(self, status: str, check: str, detail: str = ""):
    self.rows.append({"status": status, "check": check, "detail": detail})
    print(f"  [{status}] {check}" + (f": {detail}" if detail else ""))

  @property
  def failed(self) -> bool:
    return any(r["status"] == "FAIL" for r in self.rows)


def validate(onnx_path: str, spec: dict, n_latency: int = 2000,
             realtime_s: float = 0.0, obs_npy: str | None = None,
             seed: int = 0) -> tuple[Results, dict]:
  import onnxruntime as ort  # pylint: disable=g-import-not-at-top
  res, metrics = Results(), {}

  # 1) Load.
  metrics["file_mb"] = round(os.path.getsize(onnx_path) / 2**20, 3)
  try:
    import onnx  # pylint: disable=g-import-not-at-top
    from onnx import external_data_helper  # pylint: disable=g-import-not-at-top
    shallow = onnx.load(onnx_path, load_external_data=False)
    ext = [t.name for t in external_data_helper._get_all_tensors(shallow)  # pylint: disable=protected-access
           if external_data_helper.uses_external_data(t)]
    metrics["external_tensors"] = len(ext)
    if ext:
      res.add("FAIL", "single self-contained file",
              f"{len(ext)} tensor(s) stored in external data files next to the"
              " .onnx; copying only the .onnx breaks it. Fix: --write_single_file")
    else:
      res.add("PASS", "single self-contained file (no external data)")
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    opsets = {o.domain or "ai.onnx": o.version for o in model.opset_import}
    metrics["opset"] = opsets.get("ai.onnx")
    res.add("PASS", "onnx.checker", f"opset {metrics['opset']}, {metrics['file_mb']} MB")
    if spec.get("opset") and metrics["opset"] and metrics["opset"] > int(spec["opset"]):
      res.add("FAIL", "opset", f"model {metrics['opset']} > allowed {spec['opset']}")
  except ImportError:
    res.add("WARN", "onnx.checker", "`onnx` not installed; skipped (onnxruntime load still checked)")
  except Exception as e:  # pylint: disable=broad-except
    res.add("FAIL", "onnx.checker", str(e)[:300])

  so = ort.SessionOptions()
  so.intra_op_num_threads = 1      # worst case: one core
  so.inter_op_num_threads = 1
  try:
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
  except Exception as e:  # pylint: disable=broad-except
    res.add("FAIL", "onnxruntime load", str(e)[:300])
    return res, metrics
  res.add("PASS", "onnxruntime load (CPUExecutionProvider, 1 thread)")

  # 2) Signature.
  for kind, got_list, want_list in (("inputs", sess.get_inputs(), spec["inputs"]),
                                    ("outputs", sess.get_outputs(), spec["outputs"])):
    if len(got_list) != len(want_list):
      res.add("FAIL", f"{kind} count", f"model {len(got_list)}, spec {len(want_list)}"
              f" (model: {[g.name for g in got_list]})")
    for g, w in zip(got_list, want_list):
      gtype = _ORT_TYPES.get(g.type, g.type)
      ok_name = g.name == w["name"]
      ok_type = gtype == w.get("dtype", "float32")
      ok_shape = len(g.shape) == len(w["shape"]) and all(
          _dim_ok(a, b) for a, b in zip(w["shape"], g.shape))
      res.add("PASS" if ok_name else "FAIL", f"{kind} name", f"model '{g.name}', spec '{w['name']}'")
      res.add("PASS" if ok_type else "FAIL", f"{kind} '{g.name}' dtype", f"model {gtype}, spec {w.get('dtype', 'float32')}")
      res.add("PASS" if ok_shape else "FAIL", f"{kind} '{g.name}' shape", f"model {g.shape}, spec {w['shape']}")
  if res.failed and len(sess.get_inputs()) != len(spec["inputs"]):
    return res, metrics

  # 3) Forward pass.
  rng = np.random.default_rng(seed)
  feeds = {}
  for g, w in zip(sess.get_inputs(), spec["inputs"]):
    shape = _concrete_shape(w["shape"], g.shape)
    dtype = np.dtype(_ORT_TYPES.get(g.type, "float32"))
    if obs_npy and len(feeds) == 0:
      x = np.load(obs_npy).astype(dtype)
      x = x.reshape((-1, *shape[1:]))[: max(1, shape[0])]
    else:
      x = rng.standard_normal(shape).astype(dtype)
    feeds[g.name] = x
  try:
    out1 = sess.run(None, feeds)
    out2 = sess.run(None, feeds)
  except Exception as e:  # pylint: disable=broad-except
    res.add("FAIL", "forward pass", str(e)[:300])
    return res, metrics
  for o, w, y1, y2 in zip(sess.get_outputs(), spec["outputs"], out1, out2):
    want = _concrete_shape(w["shape"], o.shape)
    res.add("PASS" if list(y1.shape) == want else "FAIL",
            f"output '{o.name}' runtime shape", f"{list(y1.shape)} (want {want})")
    res.add("PASS" if np.isfinite(y1).all() else "FAIL", f"output '{o.name}' finite")
    res.add("PASS" if np.array_equal(y1, y2) else "FAIL", f"output '{o.name}' deterministic")
    if np.issubdtype(y1.dtype, np.floating):
      metrics[f"{o.name}_absmax"] = float(np.abs(y1).max())
      if not np.abs(y1).max() > 0:
        res.add("WARN", f"output '{o.name}' all zeros", "suspicious for a trained policy")

  # 4) Latency (single thread). Warm up first.
  for _ in range(50):
    sess.run(None, feeds)
  lat = np.empty(n_latency)
  for i in range(n_latency):
    t0 = time.perf_counter()
    sess.run(None, feeds)
    lat[i] = (time.perf_counter() - t0) * 1e3
  metrics.update({"lat_ms_mean": round(float(lat.mean()), 4),
                  "lat_ms_p50": round(float(np.percentile(lat, 50)), 4),
                  "lat_ms_p99": round(float(np.percentile(lat, 99)), 4),
                  "lat_ms_max": round(float(lat.max()), 4),
                  "budget_ms": spec["budget_ms"], "n": n_latency})
  res.add("PASS" if metrics["lat_ms_p99"] < spec["budget_ms"] else "FAIL",
          "CPU latency p99 (1 thread)",
          f"{metrics['lat_ms_p99']} ms (mean {metrics['lat_ms_mean']}, max"
          f" {metrics['lat_ms_max']}) vs budget {spec['budget_ms']:.2f} ms")

  if realtime_s > 0:
    dt = 1.0 / spec["control_hz"]
    steps = int(realtime_s * spec["control_hz"])
    late, t_next = 0, time.perf_counter()
    for _ in range(steps):
      sess.run(None, feeds)
      t_next += dt
      now = time.perf_counter()
      if now > t_next:
        late += 1
      else:
        time.sleep(t_next - now)
    metrics.update({"realtime_steps": steps, "missed_deadlines": late})
    res.add("PASS" if late == 0 else "FAIL",
            f"paced {spec['control_hz']:g} Hz loop for {realtime_s:g} s",
            f"{late}/{steps} missed deadlines")
  return res, metrics


def write_single_file(onnx_path: str, out_path: str) -> None:
  """Re-saves a model with all weights embedded (models < 2 GB)."""
  import onnx  # pylint: disable=g-import-not-at-top
  model = onnx.load(onnx_path)  # pulls in external data
  onnx.save_model(model, out_path, save_as_external_data=False)


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--onnx", required=True)
  p.add_argument("--spec", default=None, help="starter-kit YAML/JSON (uses its onnx: section)")
  p.add_argument("--robot", default=None, help="robot config if no --spec (default $ROBOT or g1_29)")
  p.add_argument("--no_se", action="store_true", help="robot config: has_state_estimation=False layout")
  p.add_argument("--n", type=int, default=2000, help="timed forward passes")
  p.add_argument("--realtime_s", type=float, default=0.0, help="also run a paced loop this long")
  p.add_argument("--obs_npy", default=None, help="real observations (N, obs_dim) instead of random")
  p.add_argument("--json", default=None)
  p.add_argument("--write_single_file", default=None, metavar="OUT.onnx",
                 help="embed external weights into OUT.onnx, then validate OUT")
  args = p.parse_args(argv)
  try:
    spec = spec_from_args(args.spec, args.robot, args.no_se)
  except (OSError, ValueError) as e:
    print(f"error: {e}", file=sys.stderr)
    return 2
  if not os.path.exists(args.onnx):
    print(f"error: {args.onnx} not found", file=sys.stderr)
    return 2
  if args.write_single_file:
    write_single_file(args.onnx, args.write_single_file)
    print(f"wrote self-contained {args.write_single_file}")
    args.onnx = args.write_single_file
  print(f"Validating {args.onnx}\n  spec: {spec['source']}")
  res, metrics = validate(args.onnx, spec, args.n, args.realtime_s, args.obs_npy)
  verdict = "FAIL" if res.failed else "PASS"
  print(f"\n{verdict}: {sum(r['status'] == 'FAIL' for r in res.rows)} failed,"
        f" {sum(r['status'] == 'WARN' for r in res.rows)} warning(s)")
  if args.json:
    with open(args.json, "w") as f:
      json.dump({"onnx": os.path.abspath(args.onnx), "spec": spec, "verdict": verdict,
                 "checks": res.rows, "metrics": metrics}, f, indent=2)
  return 1 if res.failed else 0


if __name__ == "__main__":
  sys.exit(main())
