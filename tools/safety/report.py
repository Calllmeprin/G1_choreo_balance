"""Report output for the safety check: console table, markdown, JSON."""

from __future__ import annotations

import dataclasses
import json

# ============================================================================
# Formatting helpers.
# ============================================================================
def _fmt(v) -> str:
  if v is None:
    return "-"
  if isinstance(v, float):
    return f"{v:.4g}"
  return str(v)


def verdict(scenario_rows: list, static_rows: list) -> str:
  """FAIL if any required check failed (WARN/INFO never fail the gate)."""
  for r in static_rows:
    if r.status == "FAIL":
      return "FAIL"
  for row in scenario_rows:
    if row.get("error") and row["required"]:
      return "FAIL"
    if any(r.status == "FAIL" for r in row["results"]):
      return "FAIL"
  return "PASS"


# ============================================================================
# Console.
# ============================================================================
def print_console(meta: dict, static_rows: list, scenario_rows: list, overall: str) -> None:
  print(f"\n=== safety check: {meta['onnx']} ({meta['robot']}, "
        f"{meta['motion_seconds']:.1f} s clip) ===")
  for r in static_rows:
    print(f"  [{r.status:4}] static/{r.name}: {_fmt(r.value)} {r.detail}")
  for row in scenario_rows:
    tag = "required" if row["required"] else "optional"
    if row.get("error"):
      st = "FAIL" if row["required"] else "WARN"
      print(f"  [{st:4}] {row['name']} ({tag}): ERROR {row['error']}")
      continue
    bad = [r for r in row["results"] if r.status in ("FAIL", "WARN")]
    st = "FAIL" if any(r.status == "FAIL" for r in bad) else (
        "WARN" if bad else "PASS")
    surv = next(r for r in row["results"] if r.name == "survival_rate")
    print(f"  [{st:4}] {row['name']} ({tag}, {row['seconds']:.1f} s CPU): "
          f"survival {surv.detail}")
    for r in bad:
      print(f"         {r.status} {r.name} = {_fmt(r.value)} {r.unit} "
            f"(limit {r.op} {_fmt(r.limit)}) {r.detail}")
  print(f"\nOVERALL: {overall}\n")


# ============================================================================
# Markdown.
# ============================================================================
def to_markdown(meta: dict, static_rows: list, scenario_rows: list, overall: str) -> str:
  lines = [f"# Safety check: **{overall}**", ""]
  lines += [f"- {k}: `{v}`" for k, v in meta.items()]
  lines += ["", "## Static ONNX checks", "", "| check | status | value | detail |",
            "|---|---|---|---|"]
  lines += [f"| {r.name} | {r.status} | {_fmt(r.value)} | {r.detail} |"
            for r in static_rows]
  # One summary table: scenario x key metrics.
  keys = ["survival_rate", "joint_limit_margin_min", "torque_sat_frac",
          "joint_vel_max", "action_rate_max", "action_jerk_max", "tilt_max",
          "self_collision_frac", "nonfoot_ground_frac", "torso_err_mean"]
  lines += ["", "## Scenarios", "",
            "| scenario | req | verdict | " + " | ".join(keys) + " |",
            "|---" * (len(keys) + 3) + "|"]
  for row in scenario_rows:
    if row.get("error"):
      lines.append(f"| {row['name']} | {'Y' if row['required'] else 'n'} | ERROR "
                   f"| {row['error']} |" + " |" * (len(keys) - 1))
      continue
    by = {r.name: r for r in row["results"]}
    st = "FAIL" if any(r.status == "FAIL" for r in row["results"]) else (
        "WARN" if any(r.status == "WARN" for r in row["results"]) else "PASS")
    cells = []
    for k in keys:
      r = by.get(k)
      mark = "" if r is None or r.status in ("PASS", "INFO") else " ❌"
      cells.append((_fmt(r.value) if r else "-") + mark)
    lines.append(f"| {row['name']} | {'Y' if row['required'] else 'n'} | {st} | "
                 + " | ".join(cells) + " |")
  # Failures in full.
  lines += ["", "## Failures and warnings", ""]
  any_bad = False
  for row in scenario_rows:
    for r in row.get("results", []):
      if r.status in ("FAIL", "WARN"):
        any_bad = True
        lines.append(f"- **{r.status}** `{row['name']}` {r.name} = {_fmt(r.value)} "
                     f"{r.unit} (limit {r.op} {_fmt(r.limit)}) {r.detail}")
  if not any_bad:
    lines.append("- none")
  return "\n".join(lines) + "\n"


# ============================================================================
# JSON.
# ============================================================================
def to_json(meta, static_rows, scenario_rows, overall, cfg) -> str:
  return json.dumps({
      "overall": overall, "meta": meta, "config": cfg,
      "static": [dataclasses.asdict(r) for r in static_rows],
      "scenarios": [{**{k: v for k, v in row.items() if k != "results"},
                     "results": [dataclasses.asdict(r) for r in row.get("results", [])]}
                    for row in scenario_rows],
  }, indent=1, default=str)
