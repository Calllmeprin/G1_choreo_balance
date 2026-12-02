"""Print a results.csv written by eval/benchmark.py as a Markdown table.

Usage:
  python tools/results_table.py results/walk_baseline_n30/results.csv

Prints one table per checkpoint label, so the exact numbers can be pasted into
the README without retyping them.
"""

import csv
import sys


def _f(row, key, digits):
  value = float(row[key])
  return "n/a" if value != value else f"{value:.{digits}f}"


def main(path: str) -> None:
  with open(path, newline="", encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
  labels = list(dict.fromkeys(r["label"] for r in rows))
  for label in labels:
    print(f"\n**{label}**\n")
    print(
        "| Push scale | Survived | Survival (95% CI) | Body pos. err. (m) "
        "| Joint pos. err. (rad) | Anchor pos. err. (m) | Action rate |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
      if r["label"] != label:
        continue
      n = int(float(r["n_episodes"]))
      rate = float(r["survival_rate"])
      survived = round(rate * n)
      if float(r["push_scale"]) == 0:
        # Every episode is identical without pushes, so no interval is reported.
        ci = f"{rate:.2f} (deterministic)"
      else:
        ci = f"{rate:.2f} [{_f(r, 'survival_ci_low', 2)}, {_f(r, 'survival_ci_high', 2)}]"
      print(
          f"| {float(r['push_scale']):g}x | {survived}/{n} | {ci} "
          f"| {_f(r, 'bench/err_body_pos', 3)} | {_f(r, 'bench/err_joint_pos', 2)} "
          f"| {_f(r, 'bench/err_anchor_pos', 2)} | {_f(r, 'action_rate', 2)} |"
      )


if __name__ == "__main__":
  if len(sys.argv) != 2:
    sys.exit(__doc__)
  main(sys.argv[1])
