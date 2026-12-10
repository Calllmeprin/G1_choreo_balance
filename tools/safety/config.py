"""Config loading for the safety check: default.yaml + overrides.

Order (later wins): tools/safety/default.yaml -> --config files -> --set k=v.
`--set` paths are dotted (scenarios.push_2x.required=true); values are parsed
as YAML, so 25, true, null and [1, 2] all work.
"""

from __future__ import annotations

import copy
import os
from typing import Any

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "default.yaml")
# Threshold profiles = one YAML each, merged on top of default.yaml.
#   ness   : default.yaml as is (PR #6 gate, 18 scenarios)
#   prince : Prince's self-check (push sweep 0/1/2x, his thresholds, WARN levels)
PROFILES_DIR = os.path.join(HERE, "profiles")
PROFILES = ("ness", "prince")


# --- merging ----------------------------------------------------------------
def deep_merge(base: dict, over: dict) -> dict:
  """Returns base updated recursively with over (dicts merge, rest replace)."""
  out = copy.deepcopy(base)
  for k, v in (over or {}).items():
    if isinstance(v, dict) and isinstance(out.get(k), dict):
      out[k] = deep_merge(out[k], v)
    else:
      out[k] = copy.deepcopy(v)
  return out


def apply_set(cfg: dict, assignment: str) -> dict:
  """Applies one 'a.b.c=value' override in place and returns cfg."""
  if "=" not in assignment:
    raise ValueError(f"--set needs key=value, got {assignment!r}")
  path, raw = assignment.split("=", 1)
  keys = [k for k in path.strip().split(".") if k]
  node = cfg
  for k in keys[:-1]:
    node = node.setdefault(k, {})
    if not isinstance(node, dict):
      raise ValueError(f"--set {path}: {k} is not a mapping")
  node[keys[-1]] = yaml.safe_load(raw)
  return cfg


def merge_profile(cfg: dict, prof_cfg: dict) -> dict:
  """Merges a profile YAML; keys listed in its `_replace` are replaced whole."""
  prof_cfg = dict(prof_cfg or {})
  replace = prof_cfg.pop("_replace", []) or []
  out = deep_merge(cfg, {k: v for k, v in prof_cfg.items() if k not in replace})
  for k in replace:
    out[k] = copy.deepcopy(prof_cfg.get(k))
  return out


def push_sweep_scenarios(sweep: dict, scales: list[float] | None = None,
                         episodes: int | None = None) -> dict:
  """Prince-style sweep: one scenario per push scale, rules picked by level.

  sweep = {scales: [...], episodes: N, rules: [{max_push, min_survival,
  thresholds, warn_only}, ...]}; the first rule with scale <= max_push wins.
  """
  scales = list(scales if scales is not None else sweep.get("scales", [0, 1, 2]))
  n = int(episodes if episodes is not None else sweep.get("episodes", 10))
  out = {}
  for s in scales:
    s = float(s)
    rule = next((r for r in sweep.get("rules", [])
                 if s <= float(r.get("max_push", float("inf")))), {})
    out[f"push_{s:g}x"] = {
        "required": bool(rule.get("required", True)), "seeds": n, "push_scale": s,
        "min_survival": float(rule.get("min_survival", 1.0)),
        "thresholds": copy.deepcopy(rule.get("thresholds") or {}),
        "warn_only": list(rule.get("warn_only") or [])}
  return out


# --- public entry point -------------------------------------------------------
def load_config(extra_files: list[str] | None = None,
                sets: list[str] | None = None, profile: str = "ness",
                push_scales: list[float] | None = None,
                episodes: int | None = None) -> dict[str, Any]:
  """default.yaml -> threshold profile -> --config files -> --set k=v."""
  with open(DEFAULT_CONFIG, encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
  if profile not in PROFILES:
    raise ValueError(f"unknown threshold profile {profile!r}; have {PROFILES}")
  if profile != "ness":
    with open(os.path.join(PROFILES_DIR, f"{profile}.yaml"), encoding="utf-8") as f:
      cfg = merge_profile(cfg, yaml.safe_load(f))
  # A push sweep (Prince's --push_scales/--episodes) becomes plain scenarios.
  if cfg.get("push_sweep") is not None and (
      push_scales is not None or episodes is not None or not cfg.get("scenarios")):
    cfg["scenarios"] = push_sweep_scenarios(cfg["push_sweep"], push_scales, episodes)
  cfg["profile"] = profile
  for path in extra_files or []:
    with open(path, encoding="utf-8") as f:
      cfg = deep_merge(cfg, yaml.safe_load(f) or {})
  for s in sets or []:
    apply_set(cfg, s)
  # A scenario set to null (e.g. --set scenarios.combined=null) is dropped.
  cfg["scenarios"] = {k: (v or {}) for k, v in cfg["scenarios"].items()
                      if v is not None}
  return cfg


def scenario_thresholds(cfg: dict, scenario: dict) -> dict:
  """Global thresholds with the scenario's own overrides on top."""
  return deep_merge(cfg["thresholds"], scenario.get("thresholds") or {})
