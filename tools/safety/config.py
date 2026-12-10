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


# --- public entry point -------------------------------------------------------
def load_config(extra_files: list[str] | None = None,
                sets: list[str] | None = None) -> dict[str, Any]:
  with open(DEFAULT_CONFIG, encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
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
