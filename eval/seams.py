"""Seam metrics: does the robot stumble where two clips are joined?

A "routine" is several clips chained into one reference motion (see
tools/routine/chain_clips.py, or Prince's blend tool). The joins ("seams") are
where continuity breaks first, so we score a window of +-window_s around each
seam against the rest of the episode:

  seam_falls        episodes whose FIRST failure is inside a seam window
  seam_body_err     mean per-step body position error inside seam windows (m)
  base_body_err     same outside the windows
  seam_err_ratio    seam_body_err / base_body_err   (> 1.3 = look at the video)
  seam_arate        mean per-step squared action change inside windows
  seam_arate_ratio  seam_arate / base_arate          (jerk at the join)
  worst_seam_s      the seam with the highest body error

Sidecar format (written next to the routine CSV, `<name>.seams.json`):

  {"seams_s": [12.4, 30.1], "window_s": 0.5,
   "segments": [{"name": "...", "start_s": 0.0, "end_s": 12.4}, ...]}

Only "seams_s" is required. Times are on the robot timeline (after any SPEED
time-warp, relative to the first frame the robot tracks).

numpy only: unit-testable on any machine.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np

DEFAULT_WINDOW_S = 0.5


def load(path: str) -> tuple[list[float], float]:
  """Reads a seams sidecar -> (seam times in s, window half-width in s)."""
  with open(path, encoding="utf-8") as f:
    d = json.load(f)
  seams = [float(s) for s in d["seams_s"]]
  return seams, float(d.get("window_s", DEFAULT_WINDOW_S))


def shift(seams_s: list[float], start_s: float, speed: float,
          end_s: float | None = None) -> list[float]:
  """Maps seam times of the source CSV onto the robot timeline.

  prep_motion slices [start_s, end_s) and time-warps by `speed` (< 1 = slower),
  so a source time t lands at (t - start_s) / speed. Seams outside the slice
  are dropped.
  """
  out = []
  for s in seams_s:
    if s < start_s or (end_s is not None and s >= end_s):
      continue
    out.append((s - start_s) / speed)
  return out


def seam_mask(n_steps: int, dt: float, seams_s: list[float],
              window_s: float) -> np.ndarray:
  """(n_steps,) bool: step t (motion time (t+1)*dt) is within a seam window."""
  t = (np.arange(n_steps) + 1) * dt
  m = np.zeros(n_steps, dtype=bool)
  for s in seams_s:
    m |= np.abs(t - s) <= window_s
  return m


def _nanmean(x: np.ndarray) -> float:
  x = x[np.isfinite(x)]
  return float(x.mean()) if x.size else float("nan")


def _ratio(a: float, b: float) -> float:
  if math.isnan(a) or math.isnan(b) or b <= 0:
    return float("nan")
  return a / b


def seam_metrics(
    step_err: np.ndarray,
    step_arate: np.ndarray,
    fail_step: np.ndarray,
    dt: float,
    seams_s: list[float],
    window_s: float = DEFAULT_WINDOW_S,
) -> tuple[dict[str, float], list[dict[str, float]]]:
  """Scores the seams of one evaluation setting.

  Args:
    step_err: (T, N) per-step body error, NaN where the world is not alive.
    step_arate: (T, N) per-step squared action change, NaN where not alive
      or no previous action.
    fail_step: (N,) first failure step, -1 if the episode survived.
    dt: control timestep (s).
    seams_s: seam times on the robot timeline (s).
    window_s: half-width of the window around each seam (s).

  Returns:
    (summary row, one row per seam inside the evaluated horizon).
  """
  n_steps = step_err.shape[0]
  horizon = n_steps * dt
  seams = [s for s in seams_s if 0 < s < horizon]
  in_win = seam_mask(n_steps, dt, seams, window_s)

  # Falls: the FIRST failure step of each episode, mapped to time.
  fails = fail_step[fail_step >= 0]
  fail_in_win = int(sum(in_win[f] for f in fails if f < n_steps))

  seam_err = _nanmean(step_err[in_win])
  base_err = _nanmean(step_err[~in_win])
  seam_ar = _nanmean(step_arate[in_win])
  base_ar = _nanmean(step_arate[~in_win])

  per_seam: list[dict[str, float]] = []
  for s in seams:
    w = seam_mask(n_steps, dt, [s], window_s)
    per_seam.append({
        "seam_s": s,
        "falls": int(sum(w[f] for f in fails if f < n_steps)),
        "body_err": _nanmean(step_err[w]),
        "arate": _nanmean(step_arate[w]),
    })
  errs = [p["body_err"] for p in per_seam]
  worst = (per_seam[int(np.nanargmax(errs))]["seam_s"]
           if errs and not all(math.isnan(e) for e in errs) else float("nan"))

  summary = {
      "n_seams": len(seams),
      "seam_falls": fail_in_win,
      "falls": int(fails.size),
      "seam_body_err": seam_err,
      "base_body_err": base_err,
      "seam_err_ratio": _ratio(seam_err, base_err),
      "seam_arate": seam_ar,
      "base_arate": base_ar,
      "seam_arate_ratio": _ratio(seam_ar, base_ar),
      "worst_seam_s": worst,
  }
  return summary, per_seam


def to_json(summary: dict[str, Any]) -> str:
  return json.dumps({k: (None if isinstance(v, float) and math.isnan(v) else v)
                     for k, v in summary.items()})


def main(argv: list[str] | None = None) -> None:
  """CLI: map a routine's sidecar onto a run's robot timeline.

    python eval/seams.py shift <in.seams.json> <out.json> --start_s 0 --speed 1
  """
  import argparse  # pylint: disable=g-import-not-at-top
  ap = argparse.ArgumentParser(description=main.__doc__)
  ap.add_argument("cmd", choices=["shift"])
  ap.add_argument("src")
  ap.add_argument("dst")
  ap.add_argument("--start_s", type=float, default=0.0)
  ap.add_argument("--speed", type=float, default=1.0)
  ap.add_argument("--end_s", type=float, default=None)
  a = ap.parse_args(argv)
  seams_s, window = load(a.src)
  out = {"seams_s": shift(seams_s, a.start_s, a.speed, a.end_s),
         "window_s": window, "source": os.path.abspath(a.src),
         "start_s": a.start_s, "speed": a.speed, "end_s": a.end_s}
  with open(a.dst, "w") as f:
    json.dump(out, f, indent=2)
  print(f"seams on robot timeline: {out['seams_s']}")


if __name__ == "__main__":
  main()
