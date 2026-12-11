"""Auto report at the end of every pipeline run.

new_clip.sh calls this last. It reads what the run produced and writes

  <run>/report.md           one page: survival 0/1/2x, body/torso error,
                            action rate, DR eval, seam metrics, red flags
  runs/report_log.md        one table row per run (newest at the bottom)
  runs/timing_log.csv       one CSV row per run (same columns as before,
                            new columns appended at the END so old rows and
                            old readers keep working)

  python pipeline/run_report.py --run runs/<run> --meta clip=dance1 iters=500 ...

Pure Python + csv/json: unit-testable without a simulator.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_run  # pylint: disable=g-import-not-at-top,wrong-import-position

# ---------------------------------------------------------------------------
# 1) Column layout of timing_log.csv.
#    OLD = what new_clip.sh wrote before this change. NEW columns go after it.
# ---------------------------------------------------------------------------

META_COLS = ("when,host,clip,start_s,end_s,speed,iters,init,branch,commit,"
             "device,nworld,train_s,eval_s").split(",")
OLD_HEADER = ",".join(META_COLS) + "," + summarize_run.HEADER
EXTRA_COLS = ["action_rate_1x", "seam_falls_1x", "seam_err_ratio_1x",
              "seam_arate_ratio_1x", "dr", "push_mult", "ep_secs",
              "dr_surv_1x", "dr_body_err_1x", "run"]
HEADER = OLD_HEADER + "," + ",".join(EXTRA_COLS)

# Red-flag thresholds: "look at the video", not pass/fail of the competition.
FLAG_SURV_1X = 0.95        # survival at training-level pushes
FLAG_SURV_0X = 1.0         # without pushes the robot must never fall
FLAG_SEAM_ERR_RATIO = 1.3  # body error at seams vs. elsewhere
FLAG_SEAM_ARATE_RATIO = 1.5


# ---------------------------------------------------------------------------
# 2) Readers.
# ---------------------------------------------------------------------------


def read_rows(path: str) -> list[dict[str, str]]:
  if not os.path.exists(path):
    return []
  with open(path, newline="") as f:
    return list(csv.DictReader(f))


def by_scale(rows: list[dict[str, str]]) -> dict[float, dict[str, str]]:
  return {float(r["push_scale"]): r for r in rows}


def num(row: dict[str, str] | None, key: str) -> float:
  """Float cell, NaN when missing/empty (never a made-up number)."""
  if row is None:
    return float("nan")
  v = row.get(key)
  try:
    return float(v) if v not in (None, "") else float("nan")
  except ValueError:
    return float("nan")


def fmt(x: float, f: str = ".3f") -> str:
  return "" if math.isnan(x) else format(x, f)


# ---------------------------------------------------------------------------
# 3) Report pieces.
# ---------------------------------------------------------------------------


def eval_table(rows: list[dict[str, str]]) -> list[str]:
  """Markdown table, one line per push scale."""
  out = ["| push | survival (95% CI) | body err m | torso err m | torso rot | "
         "joint err rad | action rate | mean fail s |",
         "|---:|---|---:|---:|---:|---:|---:|---:|"]
  for s, r in sorted(by_scale(rows).items()):
    out.append(
        f"| {s:g}x | {fmt(num(r, 'survival_rate'), '.2f')} "
        f"({fmt(num(r, 'survival_ci_low'), '.2f')}-{fmt(num(r, 'survival_ci_high'), '.2f')}, "
        f"n={int(num(r, 'n_episodes')) if not math.isnan(num(r, 'n_episodes')) else '?'}) "
        f"| {fmt(num(r, 'bench/err_body_pos'), '.4f')} "
        f"| {fmt(num(r, 'bench/err_anchor_pos'), '.4f')} "
        f"| {fmt(num(r, 'bench/err_anchor_rot'), '.3f')} "
        f"| {fmt(num(r, 'bench/err_joint_pos'), '.3f')} "
        f"| {fmt(num(r, 'action_rate'), '.3f')} "
        f"| {fmt(num(r, 'mean_fail_time_s'), '.1f')} |")
  return out


def seam_table(rows: list[dict[str, str]]) -> list[str]:
  out = ["| push | seams | falls at seam / all falls | body err seam / rest | "
         "ratio | action rate seam / rest | ratio | worst seam s |",
         "|---:|---:|---:|---|---:|---|---:|---:|"]
  for s, r in sorted(by_scale(rows).items()):
    if math.isnan(num(r, "n_seams")):
      continue
    out.append(
        f"| {s:g}x | {int(num(r, 'n_seams'))} "
        f"| {int(num(r, 'seam_falls'))} / {int(num(r, 'falls'))} "
        f"| {fmt(num(r, 'seam_body_err'), '.4f')} / {fmt(num(r, 'base_body_err'), '.4f')} "
        f"| {fmt(num(r, 'seam_err_ratio'), '.2f')} "
        f"| {fmt(num(r, 'seam_arate'), '.3f')} / {fmt(num(r, 'base_arate'), '.3f')} "
        f"| {fmt(num(r, 'seam_arate_ratio'), '.2f')} "
        f"| {fmt(num(r, 'worst_seam_s'), '.1f')} |")
  return out


def red_flags(rows: list[dict[str, str]],
              dr_rows: list[dict[str, str]]) -> list[str]:
  """Plain-language warnings. Empty list = nothing obviously wrong."""
  flags = []
  b = by_scale(rows)
  s0, s1 = num(b.get(0.0), "survival_rate"), num(b.get(1.0), "survival_rate")
  if not math.isnan(s0) and s0 < FLAG_SURV_0X:
    flags.append(f"falls WITHOUT pushes (survival 0x = {s0:.2f}): the clip or "
                 "the policy is not ready; do not ship this.")
  if not math.isnan(s1) and s1 < FLAG_SURV_1X:
    flags.append(f"survival at training pushes {s1:.2f} < {FLAG_SURV_1X}: "
                 "train longer or with PUSH_MULT=1.5.")
  for s, r in sorted(b.items()):
    if num(r, "seam_falls") > 0:
      flags.append(f"{int(num(r, 'seam_falls'))} fall(s) start at a seam "
                   f"(push {s:g}x): lengthen that blend.")
    if num(r, "seam_err_ratio") > FLAG_SEAM_ERR_RATIO:
      flags.append(f"body error at seams is {num(r, 'seam_err_ratio'):.2f}x "
                   f"the rest (push {s:g}x), worst seam at "
                   f"{fmt(num(r, 'worst_seam_s'), '.1f')} s.")
    if num(r, "seam_arate_ratio") > FLAG_SEAM_ARATE_RATIO:
      flags.append(f"actions jerk at seams ({num(r, 'seam_arate_ratio'):.2f}x "
                   f"action rate, push {s:g}x).")
  d1 = num(by_scale(dr_rows).get(1.0), "survival_rate") if dr_rows else float("nan")
  if not math.isnan(d1) and d1 < FLAG_SURV_1X:
    flags.append(f"under domain randomization survival 1x = {d1:.2f}: "
                 "sim-to-real margin is thin.")
  return flags


def build_report(run: str, meta: dict[str, str]) -> tuple[str, dict[str, str]]:
  """Returns (markdown text, extra timing-log cells)."""
  rows = read_rows(os.path.join(run, "eval", "results.csv"))
  dr_rows = read_rows(os.path.join(run, "eval_dr", "results.csv"))
  b, bd = by_scale(rows), by_scale(dr_rows)
  name = os.path.basename(os.path.normpath(run))

  md = [f"# Run report: {name}", ""]
  md.append(
      f"- clip `{meta.get('clip', '?')}` slice {meta.get('start_s', '0')}-"
      f"{meta.get('end_s', '') or 'end'} s, speed {meta.get('speed', '1.0')}, "
      f"eval episode {meta.get('ep_secs', '?')} s")
  md.append(
      f"- robot `{meta.get('robot', '?')}`, {meta.get('iters', '?')} iters "
      f"({meta.get('init') or 'scratch'}), train {meta.get('train_s', '?')} s, "
      f"{meta.get('nworld', '?')} envs on {meta.get('device', '?')}"
      + (" (**bf16** PPO update)" if meta.get("bf16") == "1" else "")
      + (f", auto-resumes {meta['resumes']}" if meta.get("resumes", "0") not in ("", "0") else ""))
  md.append(
      f"- playground `{meta.get('branch', '?')}@{meta.get('commit', '?')}`, "
      f"DR **{meta.get('dr', 'none')}**, push mult {meta.get('push_mult', '1') or '1'}")
  md.append("")

  flags = red_flags(rows, dr_rows)
  md.append("## Verdict")
  md += [f"- ⚠ {f}" for f in flags] or ["- ✅ no red flags"]
  md.append("")

  md.append("## Nominal eval (no randomization, play mode)")
  md += eval_table(rows) if rows else ["(no eval/results.csv: eval failed?)"]
  md.append("")
  if dr_rows:
    md.append("## Eval under domain randomization "
              f"({meta.get('eval_dr') or meta.get('dr', '?')}, policy trained with DR {meta.get('dr', '?')})")
    md += eval_table(dr_rows)
    md.append("")
  if any(not math.isnan(num(r, "n_seams")) for r in rows):
    md.append("## Seams (continuity)")
    md += seam_table(rows)
    md.append("")
    md.append("Window = +-0.5 s around each seam (see eval/seams.py). Per-seam "
              "numbers: `eval/seams.csv`.")
    md.append("")
  md.append("## Files")
  for f in ("demo.mp4", "export/policy.onnx", "eval/results.csv",
            "eval/seams.csv", "eval_dr/results.csv", "dr.json", "seams.json",
            "pipeline.log"):
    if os.path.exists(os.path.join(run, f)):
      md.append(f"- `{f}`")
  md.append("")

  r1 = b.get(1.0)
  extra = {
      "action_rate_1x": fmt(num(r1, "action_rate"), ".4f"),
      "seam_falls_1x": fmt(num(r1, "seam_falls"), ".0f"),
      "seam_err_ratio_1x": fmt(num(r1, "seam_err_ratio"), ".3f"),
      "seam_arate_ratio_1x": fmt(num(r1, "seam_arate_ratio"), ".3f"),
      "dr": meta.get("dr", "none"),
      "push_mult": meta.get("push_mult", ""),
      "ep_secs": meta.get("ep_secs", ""),
      "dr_surv_1x": fmt(num(bd.get(1.0), "survival_rate"), ".3f"),
      "dr_body_err_1x": fmt(num(bd.get(1.0), "bench/err_body_pos"), ".4f"),
      "run": name,
  }
  return "\n".join(md), extra


# ---------------------------------------------------------------------------
# 4) Writers.
# ---------------------------------------------------------------------------


def ensure_header(path: str, header: str = HEADER) -> None:
  """Creates the log, or upgrades an OLD header in place (rows untouched).

  Old rows simply have fewer cells; csv readers fill the new columns with
  empty values. A header we do not recognise is left alone (we never rewrite
  someone else's file), and a warning is printed.
  """
  if not os.path.exists(path) or os.path.getsize(path) == 0:
    with open(path, "w") as f:
      f.write(header + "\n")
    return
  with open(path) as f:
    lines = f.read().splitlines(keepends=True)
  first = lines[0].rstrip("\r\n")
  if first == header:
    return
  if header.startswith(first + ","):
    lines[0] = header + "\n"
    with open(path, "w") as f:
      f.writelines(lines)
    print(f"[run_report] upgraded header of {path}")
  else:
    print(f"[run_report] WARNING: unknown header in {path}; appending anyway")


def timing_row(meta: dict[str, str], fragment: str, extra: dict[str, str]) -> str:
  cells = [meta.get(c, "") for c in META_COLS]
  return ",".join(cells) + "," + fragment + "," + ",".join(
      extra[c] for c in EXTRA_COLS)


def append_report_log(path: str, meta: dict[str, str], extra: dict[str, str],
                      fragment: str) -> None:
  new = not os.path.exists(path)
  s0, s1, s2, body, torso = (fragment.split(",") + [""] * 5)[:5]
  with open(path, "a") as f:
    if new:
      f.write("# Run log (auto, one row per pipeline run)\n\n"
              "| when | run | DR | iters | surv 0/1/2x | body err 1x | torso err 1x "
              "| action rate 1x | seam falls / err ratio 1x | DR surv 1x |\n"
              "|---|---|---|---:|---|---:|---:|---:|---|---:|\n")
    f.write(f"| {meta.get('when', '')} | [{extra['run']}]({extra['run']}/report.md) "
            f"| {extra['dr']} | {meta.get('iters', '')} | {s0}/{s1}/{s2} | {body} "
            f"| {torso} | {extra['action_rate_1x']} "
            f"| {extra['seam_falls_1x'] or '-'} / {extra['seam_err_ratio_1x'] or '-'} "
            f"| {extra['dr_surv_1x'] or '-'} |\n")


def main(argv: list[str] | None = None) -> None:
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--run", required=True, help="run folder")
  ap.add_argument("--timing_log", default=None,
                  help="default: <run>/../timing_log.csv")
  ap.add_argument("--report_log", default=None,
                  help="default: <run>/../report_log.md")
  ap.add_argument("--meta", nargs="*", default=[], help="key=value pairs")
  a = ap.parse_args(argv)

  meta = dict(kv.split("=", 1) for kv in a.meta)
  run = os.path.abspath(a.run)
  runs_dir = os.path.dirname(run)
  res = os.path.join(run, "eval", "results.csv")
  fragment = (summarize_run.summarize(res) if os.path.exists(res)
              else ",".join([""] * len(summarize_run.HEADER.split(","))))

  md, extra = build_report(run, meta)
  with open(os.path.join(run, "report.md"), "w") as f:
    f.write(md)

  tlog = a.timing_log or os.path.join(runs_dir, "timing_log.csv")
  ensure_header(tlog)
  with open(tlog, "a") as f:
    f.write(timing_row(meta, fragment, extra) + "\n")
  append_report_log(a.report_log or os.path.join(runs_dir, "report_log.md"),
                    meta, extra, fragment)
  print(f"== report: {os.path.join(run, 'report.md')}")
  print(f"== {fragment} | dr={extra['dr']} seam_falls_1x={extra['seam_falls_1x']}"
        f" seam_err_ratio_1x={extra['seam_err_ratio_1x']}")


if __name__ == "__main__":
  main()
