"""Collapse a quick-eval results.csv into one CSV fragment for timing_log.csv.

Output columns: surv_0x, surv_1x, surv_2x, body_err_1x, torso_err_1x.
Kept separate (and dependency-free) so it is unit-testable and so the shell
script does not need inline Python with quoting traps.

  python pipeline/summarize_run.py runs/<run>/eval/results.csv
  python pipeline/summarize_run.py --header
"""

from __future__ import annotations

import csv
import sys

SCALES = (0.0, 1.0, 2.0)
HEADER = "surv_0x,surv_1x,surv_2x,body_err_1x,torso_err_1x"


def summarize(path: str) -> str:
  # Index rows by push scale (one checkpoint per quick eval).
  by_scale: dict[float, dict[str, str]] = {}
  with open(path, newline="") as f:
    for row in csv.DictReader(f):
      by_scale[float(row["push_scale"])] = row

  def get(scale: float, key: str, fmt: str) -> str:
    row = by_scale.get(scale)
    if row is None or row.get(key) in (None, "", "nan"):
      return ""  # missing scale -> empty cell, never a made-up number
    return format(float(row[key]), fmt)

  cells = [get(s, "survival_rate", ".3f") for s in SCALES]
  cells += [get(1.0, "bench/err_body_pos", ".4f"),
            get(1.0, "bench/err_anchor_pos", ".4f")]
  return ",".join(cells)


if __name__ == "__main__":
  if len(sys.argv) == 2 and sys.argv[1] == "--header":
    print(HEADER)
  elif len(sys.argv) == 2:
    print(summarize(sys.argv[1]))
  else:
    sys.exit(__doc__)
