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


def verdict_detail(scenario_rows: list, static_rows: list, overall: str) -> str:
  """"PASS with warnings" (Prince's wording) when PASS but something WARNs."""
  if overall != "PASS":
    return overall
  warn = any(r.status == "WARN" for r in static_rows) or any(
      (row.get("error") and not row["required"]) or
      any(r.status == "WARN" for r in row.get("results", []))
      for row in scenario_rows)
  return "PASS with warnings" if warn else "PASS"


def summary(scenario_rows: list, overall: str, detail: str) -> dict:
  """Compact JSON: verdict + every metric's worst value per scenario."""
  out = {"verdict": overall, "verdict_detail": detail, "scenarios": {}}
  for row in scenario_rows:
    if row.get("error"):
      out["scenarios"][row["name"]] = {"error": row["error"], "required": row["required"]}
      continue
    res = row["results"]
    out["scenarios"][row["name"]] = {
        "required": row["required"], "seeds": row.get("seeds"),
        "status": ("FAIL" if any(r.status == "FAIL" for r in res) else
                   "WARN" if any(r.status == "WARN" for r in res) else "PASS"),
        "metrics": {r.name: r.value for r in res},
        "flags": [f"{r.status} {r.name}={_fmt(r.value)} (limit {r.op} {_fmt(r.limit)})"
                  for r in res if r.status in ("FAIL", "WARN")]}
  return out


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
    if row.get("fall_phases"):
      print("         falls by stage phase: " + ", ".join(
          f"{k} {v}" for k, v in row["fall_phases"].items()))
    for line in _sens_lines(row, top=2):
      print("         " + line)
  print(f"\nOVERALL: {overall}\n")


def _sens_lines(row: dict, top: int = 99) -> list:
  """'friction_scale: 0.50-0.75 4/13 fell | ...' for the params that matter most."""
  rows = row.get("sensitivity") or []
  if not rows or not any(r["falls"] for r in rows):
    return []
  from tools.safety import sensitivity  # pylint: disable=g-import-not-at-top
  spread = sensitivity.spread(rows)
  order = sorted(spread, key=lambda k: -spread[k])[:top]
  out = []
  for k in order:
    cells = [f"{r['lo']:.3g}-{r['hi']:.3g}: {r['falls']}/{r['n']}"
             for r in rows if r["param"] == k]
    out.append(f"{k} (falls per range): " + " | ".join(cells))
  return out


# ============================================================================
# Markdown.
# ============================================================================
def to_markdown(meta: dict, static_rows: list, scenario_rows: list, overall: str,
                detail: str | None = None) -> str:
  lines = [f"# Safety check: **{detail or overall}**", ""]
  lines += [f"- {k}: `{v}`" for k, v in meta.items()]
  lines += ["", "## Static ONNX checks", "", "| check | status | value | detail |",
            "|---|---|---|---|"]
  lines += [f"| {r.name} | {r.status} | {_fmt(r.value)} | {r.detail} |"
            for r in static_rows]
  # One summary table: scenario x key metrics.
  keys = ["survival_rate", "joint_limit_margin_min", "torque_sat_frac",
          "joint_vel_max", "action_rate_max", "startup_jump_max",
          "action_jerk_max", "tilt_max",
          "self_collision_frac", "nonfoot_ground_frac", "torso_err_mean",
          "drift_xy_max"]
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
      mark = ("" if r is None or r.status in ("PASS", "INFO")
              else " ⚠️" if r.status == "WARN" else " ❌")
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
  # Stage shows and sampled perturbations.
  sens = [row for row in scenario_rows if _sens_lines(row) or row.get("fall_phases")]
  if sens:
    lines += ["", "## Where and why it falls (sampled scenarios)", "",
              "Fall count per range of each sampled parameter, strongest first. "
              "One-factor view of a joint random draw: confirm a factor with a "
              "scenario that varies only it.", ""]
    for row in sens:
      lines.append(f"### {row['name']}")
      if row.get("fall_phases"):
        lines.append("- falls by stage phase: " + ", ".join(
            f"{k} {v}" for k, v in row["fall_phases"].items()))
      lines += [f"- {x}" for x in _sens_lines(row)]
      lines.append("")
  return "\n".join(lines) + "\n"


# ============================================================================
# JSON.
# ============================================================================
def to_json(meta, static_rows, scenario_rows, overall, cfg, detail=None) -> str:
  return json.dumps({
      "overall": overall, "overall_detail": detail or overall, "meta": meta,
      "config": cfg,
      "static": [dataclasses.asdict(r) for r in static_rows],
      "scenarios": [{**{k: v for k, v in row.items() if k != "results"},
                     "results": [dataclasses.asdict(r) for r in row.get("results", [])]}
                    for row in scenario_rows],
  }, indent=1, default=str)
