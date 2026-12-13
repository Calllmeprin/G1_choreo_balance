"""CPU inference latency of a policy ONNX: p50/p90/p99/max per thread setting.

The robot PC runs the policy at 50 Hz (20 ms budget) next to other processes.
This measures one forward pass (batch 1, the deliverable's real input shape)
under several onnxruntime session settings, so we can pick what to recommend
and see the tail (p99, max) that a real-time loop cares about.

  .venv-tools/bin/python tools/onnx_latency.py --onnx runs/x/export/policy.onnx \\
      --threads 1,2,4 --n 20000 --json lat.json [--pin_core 3] [--paced_s 10]

Per config: intra_op threads x {sequential, parallel executor} x graph
optimization {all, basic}; spinning on/off for the multi-thread ones. Also
the input-copy cost (numpy -> ort) is part of every timed call, like in a
real control loop. --paced_s N runs a real 50 Hz loop with the best and the
1-thread config and counts deadline misses (sleep jitter included).
Needs numpy + onnxruntime. Linux/Windows/macOS (--pin_core: Linux only).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np


def make_session(path: str, threads: int, parallel: bool, opt: str, spin: bool):
  import onnxruntime as ort  # pylint: disable=g-import-not-at-top
  so = ort.SessionOptions()
  so.intra_op_num_threads = threads
  so.inter_op_num_threads = 1
  so.execution_mode = (ort.ExecutionMode.ORT_PARALLEL if parallel
                       else ort.ExecutionMode.ORT_SEQUENTIAL)
  so.graph_optimization_level = {
      "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
      "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
      "none": ort.GraphOptimizationLevel.ORT_DISABLE_ALL}[opt]
  # Spinning threads burn a core while idle but answer faster; off = robot-friendly.
  so.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
  return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def feeds_for(sess, seed: int = 0) -> dict:
  rng = np.random.default_rng(seed)
  return {i.name: rng.standard_normal([d if isinstance(d, int) and d > 0 else 1
                                       for d in i.shape]).astype(np.float32)
          for i in sess.get_inputs()}


def bench(sess, feeds: dict, n: int, warmup: int = 200) -> dict:
  for _ in range(warmup):
    sess.run(None, feeds)
  lat = np.empty(n)
  for k in range(n):
    t0 = time.perf_counter()
    sess.run(None, feeds)
    lat[k] = time.perf_counter() - t0
  lat *= 1e3
  pct = {f"p{p:g}": float(np.percentile(lat, p)) for p in (50, 90, 99, 99.9)}
  return {"mean": float(lat.mean()), **pct, "max": float(lat.max()), "n": n}


def paced(sess, feeds: dict, seconds: float, hz: float = 50.0) -> dict:
  """Real control loop: run, then sleep to the next tick; count misses."""
  dt, steps = 1.0 / hz, int(seconds * hz)
  late, worst_wake, t_next = 0, 0.0, time.perf_counter()
  for _ in range(steps):
    now = time.perf_counter()
    worst_wake = max(worst_wake, now - t_next)       # how late we woke up
    sess.run(None, feeds)
    t_next += dt
    now = time.perf_counter()
    if now > t_next:
      late += 1
    else:
      time.sleep(t_next - now)
  return {"steps": steps, "missed": late, "worst_wake_late_ms": worst_wake * 1e3}


def main(argv=None) -> int:
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--onnx", required=True, action="append",
                 help="repeatable: compare several policies")
  p.add_argument("--threads", default="1,2,4")
  p.add_argument("--n", type=int, default=10000)
  p.add_argument("--quick", action="store_true", help="only sequential+all opt")
  p.add_argument("--pin_core", type=int, help="Linux: pin this process to one core")
  p.add_argument("--paced_s", type=float, default=0.0)
  p.add_argument("--budget_ms", type=float, default=20.0)
  p.add_argument("--json")
  args = p.parse_args(argv)
  import onnxruntime as ort  # pylint: disable=g-import-not-at-top
  if args.pin_core is not None:
    if not hasattr(os, "sched_setaffinity"):
      print("--pin_core needs Linux", file=sys.stderr)
      return 2
    os.sched_setaffinity(0, {args.pin_core})
  env = {"onnxruntime": ort.__version__, "python": platform.python_version(),
         "machine": platform.machine(), "cpu": platform.processor() or platform.machine(),
         "os": platform.platform(), "cpu_count": os.cpu_count(),
         "load_avg": os.getloadavg() if hasattr(os, "getloadavg") else None,
         "pinned_core": args.pin_core}
  print(json.dumps(env))
  configs = []
  for t in [int(x) for x in args.threads.split(",")]:
    for par in ([False] if args.quick else [False, True]):
      for opt in (["all"] if args.quick else ["all", "basic"]):
        for spin in ([False] if t == 1 else [False, True]):
          configs.append((t, par, opt, spin))
  out = {"env": env, "results": []}
  for path in args.onnx:
    print(f"\n{path}")
    print(f"{'threads':>7} {'exec':>5} {'opt':>5} {'spin':>4} | {'p50':>7} {'p90':>7}"
          f" {'p99':>7} {'p99.9':>7} {'max':>7}  ms")
    best = None
    for t, par, opt, spin in configs:
      s = make_session(path, t, par, opt, spin)
      f = feeds_for(s)
      r = bench(s, f, args.n)
      row = {"onnx": path, "threads": t, "exec": "par" if par else "seq",
             "opt": opt, "spin": spin, **r}
      out["results"].append(row)
      print(f"{t:>7} {row['exec']:>5} {opt:>5} {str(spin)[0]:>4} | {r['p50']:7.4f}"
            f" {r['p90']:7.4f} {r['p99']:7.4f} {r['p99.9']:7.4f} {r['max']:7.3f}")
      if best is None or r["p99"] < best[1]["p99"]:
        best = ((t, par, opt, spin), r)
    (t, par, opt, spin), r = best
    print(f"best p99: threads={t} exec={'par' if par else 'seq'} opt={opt} spin={spin}"
          f" -> {r['p99']:.4f} ms ({100 * r['p99'] / args.budget_ms:.2f} % of"
          f" {args.budget_ms:g} ms budget)")
    if args.paced_s > 0:
      for cfg in {(1, False, "all", False), (t, par, opt, spin)}:
        s = make_session(path, *cfg)
        pr = paced(s, feeds_for(s), args.paced_s)
        out["results"].append({"onnx": path, "paced": True, "threads": cfg[0],
                               "exec": "par" if cfg[1] else "seq", "opt": cfg[2],
                               "spin": cfg[3], **pr})
        print(f"paced 50 Hz {args.paced_s:g} s, threads={cfg[0]} spin={cfg[3]}:"
              f" {pr['missed']}/{pr['steps']} missed, worst wake-up"
              f" {pr['worst_wake_late_ms']:.2f} ms late")
  if args.json:
    with open(args.json, "w", encoding="utf-8") as f:
      json.dump(out, f, indent=1)
  return 0


if __name__ == "__main__":
  sys.exit(main())
