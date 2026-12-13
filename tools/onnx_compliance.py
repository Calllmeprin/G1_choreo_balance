"""ONNX compliance checker for the deliverable policy file (CPU, any OS).

The organizers run ONE .onnx file in their own runtime, whose version we do
not know yet (15 Dec). This checks everything about the FILE that could make
it fail there, before any simulation:

  format   onnx.checker full_check + strict shape inference; IR version and
           ai.onnx opset <= what the oldest target onnxruntime supports
           (--min_ort, default 1.14); only standard domains (no com.microsoft
           contrib / custom ops); op list
  file     ONE self-contained file: no external-data tensors, no stale
           policy.onnx.data next to it; size <= --max_mb
  I/O      exactly --n_inputs/--n_outputs (default 1/1), names, float32,
           shapes (from --spec kit YAML / --robot, via tools/validate_onnx.py),
           fixed vs dynamic batch, no initializers listed as graph inputs
  runtime  current onnxruntime: load, finite, deterministic (validate_onnx);
           each --old_ort PYTHON (a venv with an older onnxruntime) loads and
           runs it and must match the current outputs (<= --tol)

  .venv-tools/bin/python tools/onnx_compliance.py --onnx deliver/policy.onnx \\
      --spec robots/kits/my_kit.yaml --old_ort ~/ort114/bin/python --json c.json
  # our torch exports are IR 10 (onnxruntime >= 1.18 only). Make an older-
  # runtime copy and check it:
  ... --write_compat deliver/policy_ort114.onnx --min_ort 1.14
  # make old-runtime venvs:  bash tools/make_old_ort_envs.sh  (uses uv)

Exit 0 = PASS (WARNs allowed), 1 = FAIL, 2 = bad input.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import validate_onnx  # pylint: disable=wrong-import-position

# onnxruntime release -> (max ai.onnx opset, max IR version) it can load.
# From https://onnxruntime.ai/docs/reference/compatibility.html (as of Dec
# 2026; the old rows are stable). The --old_ort run is the real proof.
ORT_SUPPORT = {
    "1.8": (13, 7), "1.9": (14, 7), "1.10": (15, 8), "1.11": (16, 8),
    "1.12": (17, 8), "1.13": (17, 8), "1.14": (18, 8), "1.15": (19, 9),
    "1.16": (19, 9), "1.17": (20, 9), "1.18": (21, 10), "1.19": (21, 10),
    "1.20": (21, 10),
}
STANDARD_DOMAINS = {"", "ai.onnx"}


def _ver_key(v: str) -> tuple:
  return tuple(int(x) for x in v.split(".")[:2])


def oldest_ort_for(opset: int, ir: int) -> str | None:
  """Oldest onnxruntime in the table that loads this opset + IR version."""
  for v in sorted(ORT_SUPPORT, key=_ver_key):
    o, i = ORT_SUPPORT[v]
    if opset <= o and ir <= i:
      return v
  return None


def make_compat(path: str, out: str, min_ort: str) -> tuple[int, int]:
  """Writes a copy loadable by onnxruntime >= min_ort (lower opset + IR).

  Our exports (torch 2.x) say IR 10 / opset 18 -> need onnxruntime >= 1.18.
  The policy MLP uses only Gemm/Elu/Sub/Div(/Gather/MatMul/Mul/Add), whose
  semantics are the same in every opset >= 13, so the downgrade is exact;
  main() re-runs every check (and the old-runtime parity) on the result.
  """
  import onnx  # pylint: disable=g-import-not-at-top
  from onnx import version_converter  # pylint: disable=g-import-not-at-top
  opset, ir = ORT_SUPPORT[min_ort]
  m = onnx.load(path)
  cur = {(o.domain or ""): o.version for o in m.opset_import}.get("", 0)
  if cur > opset:
    m = version_converter.convert_version(m, opset)
  m.ir_version = min(m.ir_version, ir)
  onnx.checker.check_model(m, full_check=True)
  onnx.save_model(m, out, save_as_external_data=False)
  return opset if cur > opset else cur, m.ir_version


def format_checks(path: str, res, metrics: dict, min_ort: str, max_mb: float,
                  n_in: int, n_out: int) -> None:
  import onnx  # pylint: disable=g-import-not-at-top
  from onnx import external_data_helper  # pylint: disable=g-import-not-at-top
  # --- file ---------------------------------------------------------------
  mb = os.path.getsize(path) / 2**20
  metrics["file_mb"] = round(mb, 3)
  res.add("PASS" if mb <= max_mb else "FAIL", "file size", f"{mb:.2f} MB (max {max_mb:g})")
  stale = [p for p in (path + ".data", os.path.splitext(path)[0] + ".data")
           if os.path.exists(p)]
  if stale:
    res.add("WARN", "no sidecar data file",
            f"{stale[0]} exists next to the model; the model does not use it if the"
            " single-file check passes, but do not ship it (confusing)")
  shallow = onnx.load(path, load_external_data=False)
  ext = [t.name for t in external_data_helper._get_all_tensors(shallow)  # pylint: disable=protected-access
         if external_data_helper.uses_external_data(t)]
  res.add("FAIL" if ext else "PASS", "single file (no external data)",
          f"external: {ext[:3]}" if ext else "")
  if ext:
    return
  model = onnx.load(path)
  # --- format ---------------------------------------------------------------
  try:
    onnx.checker.check_model(model, full_check=True)
    res.add("PASS", "onnx.checker full_check")
  except Exception as e:  # pylint: disable=broad-except
    res.add("FAIL", "onnx.checker full_check", str(e)[:300])
  try:
    onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
    res.add("PASS", "strict shape inference")
  except Exception as e:  # pylint: disable=broad-except
    res.add("FAIL", "strict shape inference", str(e)[:300])
  opsets = {(o.domain or ""): o.version for o in model.opset_import}
  opset, ir = opsets.get("", opsets.get("ai.onnx", 0)), model.ir_version
  metrics.update(opset=opset, ir_version=ir, producer=f"{model.producer_name} {model.producer_version}")
  odd = sorted(set(opsets) - STANDARD_DOMAINS)
  node_dom = sorted({n.domain for n in model.graph.node} - STANDARD_DOMAINS)
  res.add("FAIL" if (odd or node_dom) else "PASS", "standard ops only",
          f"non-standard domains {odd or node_dom}" if (odd or node_dom) else "ai.onnx only")
  ops = sorted({n.op_type for n in model.graph.node})
  metrics["ops"] = ops
  res.add("INFO", "op types", f"{len(model.graph.node)} nodes: {', '.join(ops)}")
  need = oldest_ort_for(opset, ir)
  metrics["oldest_ort"] = need
  lim = ORT_SUPPORT.get(min_ort)
  if lim is None:
    res.add("WARN", "opset vs onnxruntime", f"--min_ort {min_ort} not in table {sorted(ORT_SUPPORT, key=_ver_key)}")
  else:
    ok = opset <= lim[0] and ir <= lim[1]
    res.add("PASS" if ok else "FAIL", f"loads on onnxruntime >= {min_ort}",
            f"opset {opset} (max {lim[0]}), IR {ir} (max {lim[1]}); oldest ORT that"
            f" loads it: {need or 'newer than table'}"
            + ("" if ok else ". Fix: re-export with torch.onnx.export(opset_version="
               f"{lim[0]}) or onnx.version_converter + set ir_version={lim[1]}"))
  # --- graph I/O ----------------------------------------------------------------
  inits = {t.name for t in model.graph.initializer}
  real_in = [i for i in model.graph.input if i.name not in inits]
  res.add("PASS" if len(real_in) == n_in else "FAIL", "input count",
          f"{len(real_in)} (want {n_in}): {[i.name for i in real_in]}")
  res.add("PASS" if len(model.graph.output) == n_out else "FAIL", "output count",
          f"{len(model.graph.output)} (want {n_out})")
  if len(real_in) != len(model.graph.input):
    res.add("WARN", "initializers listed as inputs",
            f"{len(model.graph.input) - len(real_in)} weights are also graph inputs"
            " (old exporter style); a runtime may expect them fed. Re-export with"
            " keep_initializers_as_inputs=False")
  for kind, vis in (("input", real_in), ("output", model.graph.output)):
    for vi in vis:
      tt = vi.type.tensor_type
      dt = onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type) if tt.elem_type else None
      res.add("PASS" if dt == np.float32 else "FAIL", f"{kind} '{vi.name}' float32", str(dt))
      dims = [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?")
              for d in tt.shape.dim]
      dyn = [d for d in dims if not isinstance(d, int)]
      res.add("INFO" if not dyn else "WARN", f"{kind} '{vi.name}' shape",
              f"{dims}" + (" (dynamic dims: the runtime must feed a concrete"
                           " shape; batch 1 works)" if dyn else ""))


def old_ort_checks(path: str, pythons: list, res, metrics: dict, tol: float,
                   n_samples: int = 16, seed: int = 0) -> None:
  """Runs the model in other venvs' onnxruntime and compares outputs."""
  import onnxruntime as ort  # pylint: disable=g-import-not-at-top
  sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
  rng = np.random.default_rng(seed)
  feeds = {}
  for i in sess.get_inputs():
    shape = [d if isinstance(d, int) and d > 0 else 1 for d in i.shape]
    shape[0] = n_samples if not isinstance(i.shape[0], int) else shape[0]
    feeds[i.name] = rng.standard_normal(shape).astype(np.float32)
  ref = sess.run(None, feeds)
  runner = os.path.join(HERE, "onnx_ort_runner.py")
  metrics["old_ort"] = {}
  with tempfile.TemporaryDirectory() as td:
    inp = os.path.join(td, "in.npz")
    np.savez(inp, **feeds)
    for py in pythons:
      out = os.path.join(td, "out.npz")
      try:
        p = subprocess.run([os.path.expanduser(py), "-I", runner, os.path.abspath(path), inp, out],
                           capture_output=True, text=True, timeout=300, check=False)
        info = json.loads((p.stdout.strip().splitlines() or ["{}"])[-1])
      except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        info = {"ok": False, "ort": None, "error": f"{type(e).__name__}: {e}"}
      tag = f"onnxruntime {info.get('ort') or '?'} ({py})"
      if not info.get("ok"):
        res.add("FAIL", f"runs on {tag}", (info.get("error") or p.stderr[-300:])[:300])
        metrics["old_ort"][py] = info
        continue
      got = np.load(out)
      err = max(float(np.abs(got[o.name] - r).max())
                for o, r in zip(sess.get_outputs(), ref))
      info["max_abs_diff"] = err
      metrics["old_ort"][py] = info
      res.add("PASS" if err <= tol else "FAIL", f"runs on {tag}",
              f"max |diff| vs onnxruntime {ort.__version__} = {err:.2e} (tol {tol:g})")


def main(argv: list[str] | None = None) -> int:
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--onnx", required=True)
  p.add_argument("--spec", help="starter-kit YAML/JSON (I/O names/shapes, opset)")
  p.add_argument("--robot", help="robot config if no --spec (g1_23, r1, r1_26, ...)")
  p.add_argument("--no_se", action="store_true")
  p.add_argument("--no_signature", action="store_true",
                 help="skip name/shape-vs-spec checks (only generic compliance)")
  p.add_argument("--min_ort", default="1.14", help="oldest onnxruntime to support")
  p.add_argument("--max_mb", type=float, default=100.0)
  p.add_argument("--n_inputs", type=int, default=1)
  p.add_argument("--n_outputs", type=int, default=1)
  p.add_argument("--old_ort", action="append", default=[],
                 help="python of a venv with an older onnxruntime (repeatable)")
  p.add_argument("--tol", type=float, default=1e-4)
  p.add_argument("--write_compat", metavar="OUT.onnx",
                 help="write a copy with opset/IR lowered for --min_ort, then"
                      " check THAT file (and its parity with --onnx)")
  p.add_argument("--json")
  args = p.parse_args(argv)
  if not os.path.exists(args.onnx):
    print(f"error: {args.onnx} not found", file=sys.stderr)
    return 2
  try:
    import onnx  # pylint: disable=g-import-not-at-top,unused-import
  except ImportError:
    print("error: needs `pip install onnx`", file=sys.stderr)
    return 2
  res, metrics = validate_onnx.Results(), {}
  if args.write_compat:
    if args.min_ort not in ORT_SUPPORT:
      print(f"error: --min_ort {args.min_ort} not in table", file=sys.stderr)
      return 2
    src = args.onnx
    o, i = make_compat(src, args.write_compat, args.min_ort)
    import onnxruntime as ort  # pylint: disable=g-import-not-at-top
    a, b = (ort.InferenceSession(x, providers=["CPUExecutionProvider"]) for x in (src, args.write_compat))
    x = {t.name: np.random.default_rng(1).standard_normal(
        [d if isinstance(d, int) else 1 for d in t.shape]).astype(np.float32) for t in a.get_inputs()}
    err = max(float(np.abs(u - v).max()) for u, v in zip(a.run(None, x), b.run(None, x)))
    print(f"wrote {args.write_compat}: opset {o}, IR {i}; max |diff| vs original {err:.2e}")
    args.onnx = args.write_compat
    metrics["compat_parity_max_abs"] = err
  print(f"ONNX compliance: {args.onnx}")
  format_checks(args.onnx, res, metrics, args.min_ort, args.max_mb,
                args.n_inputs, args.n_outputs)
  if not args.no_signature:
    try:
      spec = validate_onnx.spec_from_args(args.spec, args.robot, args.no_se)
    except (OSError, ValueError, KeyError) as e:
      print(f"error: {e}", file=sys.stderr)
      return 2
    print(f"  -- signature / runtime vs {spec['source']} (tools/validate_onnx.py)")
    r2, m2 = validate_onnx.validate(args.onnx, spec, n_latency=200)
    res.rows += r2.rows
    metrics.update({k: v for k, v in m2.items() if k not in metrics})
  if args.old_ort:
    print("  -- older onnxruntime")
    old_ort_checks(args.onnx, args.old_ort, res, metrics, args.tol)
  n_fail = sum(r["status"] == "FAIL" for r in res.rows)
  n_warn = sum(r["status"] == "WARN" for r in res.rows)
  verdict = "FAIL" if n_fail else ("PASS with warnings" if n_warn else "PASS")
  print(f"\n{verdict}: {n_fail} failed, {n_warn} warning(s)")
  if args.json:
    with open(args.json, "w", encoding="utf-8") as f:
      json.dump({"onnx": os.path.abspath(args.onnx), "verdict": verdict,
                 "checks": res.rows, "metrics": metrics}, f, indent=2, default=str)
  return 1 if n_fail else 0


if __name__ == "__main__":
  sys.exit(main())
