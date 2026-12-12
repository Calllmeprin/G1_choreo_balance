"""Which perturbation makes the policy fall? Fall rate per sampled value.

For scenarios with [lo, hi] ranges (see sim.resolve_scenario) every seed draws
its own friction / mass / gains / latency... This splits the seeds into
`bins` equal-width buckets of each parameter and reports the fall rate in
each, so a report says e.g. "falls 8/12 with friction < 0.7, 1/14 above".
It is a one-factor-at-a-time view of a joint random draw: with ~40 seeds it
finds the dominant factor, not interactions. To confirm a factor, run a
scenario that varies only it.
"""

from __future__ import annotations

import numpy as np


def table(logs: list, bins: int = 3) -> list[dict]:
  """[{param, lo, hi, n, falls, fall_rate}] for every sampled parameter."""
  keys = sorted({k for l in logs for k in l.params})
  rows = []
  for k in keys:
    vals = np.array([l.params.get(k, np.nan) for l in logs], float)
    fell = np.array([l.fell for l in logs])
    good = np.isfinite(vals)
    if good.sum() < 2:
      continue
    lo, hi = float(vals[good].min()), float(vals[good].max())
    if hi - lo < 1e-9:
      continue
    edges = np.linspace(lo, hi, bins + 1)
    idx = np.clip(np.digitize(vals, edges[1:-1]), 0, bins - 1)
    for b in range(bins):
      sel = good & (idx == b)
      n = int(sel.sum())
      rows.append({"param": k, "lo": float(edges[b]), "hi": float(edges[b + 1]),
                   "n": n, "falls": int(fell[sel].sum()),
                   "fall_rate": float(fell[sel].mean()) if n else None})
  return rows


def spread(rows: list, min_n: int = 5) -> dict:
  """Per parameter: max - min fall rate over its buckets (bigger = matters more).

  Buckets with fewer than `min_n` seeds are left out (0/2 is not evidence).
  """
  out = {}
  for r in rows:
    if r["fall_rate"] is None or r["n"] < min_n:
      continue
    a = out.setdefault(r["param"], [1.0, 0.0])
    a[0], a[1] = min(a[0], r["fall_rate"]), max(a[1], r["fall_rate"])
  return {k: v[1] - v[0] for k, v in out.items()}


def phase_counts(logs: list) -> dict:
  """Falls per stage phase (hold_in / ramp_in / clip / ramp_out / hold)."""
  out = {}
  for l in logs:
    if l.fell and l.fall_phase:
      out[l.fall_phase] = out.get(l.fall_phase, 0) + 1
  return out
