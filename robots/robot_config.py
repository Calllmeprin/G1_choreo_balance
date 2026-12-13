"""Per-robot configuration loader.

Every robot-specific fact our code uses (joint count and order, default pose,
PD gains, action scale, observation layout, motion CSV width, control rate,
Playground env id) lives in robots/<name>.yaml. This module reads it.

Which robot: `load()` takes a name (`g1_29`) or a path to a YAML file. With no
argument it uses the ROBOT environment variable, defaulting to `g1_29`, so the
shell pipeline and every Python script agree without passing flags around:

    ROBOT=g1_23 pipeline/new_clip.sh clip.csv 500

Only pyyaml is needed (plus mujoco_playground for check_against_playground).
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
import re
from typing import Any

ROBOTS_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROBOT = "g1_29"


def _read_structured(path: str) -> dict:
  """Reads a .yaml/.yml (pyyaml) or .json file into a dict."""
  with open(path, encoding="utf-8") as f:
    text = f.read()
  if path.endswith(".json"):
    return json.loads(text)
  try:
    import yaml  # pylint: disable=g-import-not-at-top
  except ImportError as e:  # pragma: no cover
    raise ImportError(
        f"Reading {path} needs pyyaml (pip install pyyaml), or use a .json"
        " file with the same keys.") from e
  return yaml.safe_load(text)


def eval_size(expr: Any, nj: int) -> int:
  """Evaluates an obs/action size: an int, 'nj', or '<k>*nj' / 'nj*<k>'."""
  if isinstance(expr, int):
    return expr
  s = str(expr).replace(" ", "")
  if s.isdigit():
    return int(s)
  if s == "nj":
    return nj
  m = re.fullmatch(r"(\d+)\*nj|nj\*(\d+)", s)
  if m:
    return int(m.group(1) or m.group(2)) * nj
  raise ValueError(f"Unsupported size expression {expr!r} (use int, 'nj' or 'k*nj').")


@dataclasses.dataclass(frozen=True)
class RobotConfig:
  """Typed view of robots/<name>.yaml. `raw` keeps the whole file."""

  name: str
  path: str
  raw: dict

  # --- simple fields -------------------------------------------------------
  @property
  def env_id(self) -> str:
    return self.raw["env_id"]

  @property
  def playground_device_module(self) -> str | None:
    return self.raw.get("playground_device_module")

  @property
  def playground_env(self) -> dict[str, str]:
    """Env vars the Playground must see BEFORE it is imported (e.g. G1_VARIANT)."""
    return {str(k): str(v) for k, v in (self.raw.get("playground_env") or {}).items()}

  @property
  def csv_source_robot(self) -> str | None:
    """Another robot whose motion CSVs this robot accepts (columns mapped by name)."""
    return (self.raw.get("motion_csv") or {}).get("also_accept_robot")

  @property
  def csv_root_scale(self) -> float:
    """Leg-length ratio the Playground applies to the root of EVERY CSV it
    converts for this robot (CSV_ROOT_SCALE; R1 0.7426/0.7919). Native CSVs
    (already at this robot's size, e.g. tools/retarget output) must be
    pre-divided by it; pipeline/prep_motion.py does that."""
    return float((self.raw.get("motion_csv") or {}).get("root_scale", 1.0))

  @property
  def control_hz(self) -> float:
    return float(self.raw["control_hz"])

  @property
  def control_dt(self) -> float:
    return 1.0 / self.control_hz

  # --- joints --------------------------------------------------------------
  def _joint_field(self, key: str) -> list:
    return [j[key] for j in self.raw["joints"]]

  @property
  def joint_names(self) -> list[str]:
    return self._joint_field("name")

  @property
  def nj(self) -> int:
    return len(self.raw["joints"])

  @property
  def default_joint_pos(self) -> list[float]:
    return [float(x) for x in self._joint_field("default_pos")]

  @property
  def kp(self) -> list[float]:
    return [float(x) for x in self._joint_field("kp")]

  @property
  def kd(self) -> list[float]:
    return [float(x) for x in self._joint_field("kd")]

  @property
  def effort_limit(self) -> list[float]:
    return [float(x) for x in self._joint_field("effort_limit")]

  @property
  def action_scale(self) -> list[float]:
    return [float(x) for x in self._joint_field("action_scale")]

  @property
  def action_dim(self) -> int:
    return eval_size(self.raw["action"]["dim_expr"], self.nj)

  # --- motion CSV ----------------------------------------------------------
  @property
  def csv_input_fps(self) -> float:
    return float(self.raw["motion_csv"]["input_fps"])

  @property
  def csv_num_cols(self) -> int:
    c = self.raw["motion_csv"]
    return int(c["root_pos_cols"]) + int(c["root_quat_cols"]) + self.nj

  @property
  def lint_min_root_height_m(self) -> float:
    return float(self.raw["lint"]["min_root_height_m"])

  # --- observations --------------------------------------------------------
  def actor_obs_layout(self, has_state_estimation: bool = True,
                       labels: bool = False) -> list[tuple[str, int]]:
    """[(term, size), ...] in concatenation order (labels=True: long text)."""
    out = []
    for term in self.raw["actor_obs"]:
      if term.get("needs_state_estimation") and not has_state_estimation:
        continue
      key = term.get("label", term["name"]) if labels else term["name"]
      out.append((key, eval_size(term["size"], self.nj)))
    return out

  def actor_obs_dim(self, has_state_estimation: bool = True) -> int:
    return sum(n for _, n in self.actor_obs_layout(has_state_estimation))

  def expected_actor_obs_dim(self, has_state_estimation: bool = True
                             ) -> int | None:
    exp = self.raw.get("expected_actor_obs_dim") or {}
    key = ("with_state_estimation" if has_state_estimation
           else "without_state_estimation")
    return exp.get(key)

  # --- ONNX contract -------------------------------------------------------
  def onnx_spec(self, has_state_estimation: bool = True) -> dict:
    """The ONNX I/O spec with symbolic dims resolved to numbers.

    Shape entries may be ints, 'nj'-expressions, 'actor_obs' (the actor obs
    width for this has_state_estimation), or null/strings that are not
    expressions (dynamic dims, kept as-is).
    """
    obs = self.actor_obs_dim(has_state_estimation)

    def dim(d):
      if d == "actor_obs":
        return obs
      try:
        return eval_size(d, self.nj)
      except ValueError:
        return d  # dynamic / symbolic batch dim
      except TypeError:
        return d

    def io(lst):
      return [{"name": t["name"], "dtype": t.get("dtype", "float32"),
               "shape": [dim(d) for d in t["shape"]]} for t in lst]

    o = self.raw["onnx"]
    return {"inputs": io(o["inputs"]), "outputs": io(o["outputs"]),
            "control_hz": self.control_hz}

  # --- validation ----------------------------------------------------------
  def validate(self) -> list[str]:
    """Internal consistency problems (empty list = fine)."""
    errs = []
    names = self.joint_names
    if len(set(names)) != len(names):
      errs.append("duplicate joint names")
    for key in ("default_pos", "kp", "kd", "effort_limit", "action_scale"):
      missing = [j["name"] for j in self.raw["joints"] if key not in j]
      if missing:
        errs.append(f"joints missing {key}: {missing}")
    if self.action_dim != self.nj:
      errs.append(f"action dim {self.action_dim} != nj {self.nj}"
                  " (non joint-offset actions are not supported by our code)")
    for se in (True, False):
      exp = self.expected_actor_obs_dim(se)
      got = self.actor_obs_dim(se)
      if exp is not None and exp != got:
        errs.append(f"actor obs dim (state_estimation={se}) = {got},"
                    f" expected_actor_obs_dim says {exp}")
    return errs


def resolve_path(name_or_path: str | None = None) -> str:
  """'g1_29' -> robots/g1_29.yaml; a path is returned as-is."""
  ref = name_or_path or os.environ.get("ROBOT") or DEFAULT_ROBOT
  if os.path.sep in ref or ref.endswith((".yaml", ".yml", ".json")):
    return ref
  for ext in (".yaml", ".yml", ".json"):
    p = os.path.join(ROBOTS_DIR, ref + ext)
    if os.path.exists(p):
      return p
  raise FileNotFoundError(
      f"No robot config '{ref}' in {ROBOTS_DIR} (have:"
      f" {sorted(f for f in os.listdir(ROBOTS_DIR) if f.endswith('.yaml'))})")


def load(name_or_path: str | None = None) -> RobotConfig:
  path = resolve_path(name_or_path)
  raw = _read_structured(path)
  cfg = RobotConfig(name=raw.get("name", os.path.basename(path)), path=path,
                    raw=raw)
  errs = cfg.validate()
  if errs:
    raise ValueError(f"{path}: " + "; ".join(errs))
  return cfg


def apply_playground_env(cfg: RobotConfig) -> None:
  """Exports cfg.playground_env into os.environ for this process and children.

  Call it at an entry point before anything imports mujoco_playground. A value
  already set to something else is an error: the Playground reads these at
  import time, so the process would silently build the wrong robot.
  """
  for k, v in cfg.playground_env.items():
    cur = os.environ.get(k)
    if cur is not None and cur != v:
      raise RuntimeError(
          f"robot {cfg.name} needs {k}={v} but the environment has {k}={cur}."
          f" Unset {k} or pick the matching ROBOT.")
    os.environ[k] = v


def map_csv_columns(motion: "Any", cfg: RobotConfig) -> "Any":
  """Maps a source robot's CSV (cfg.csv_source_robot) to cfg's joints by name.

  Root columns (pos 3 + quat 4) are kept; joint columns are selected in cfg's
  joint order. Returns the input unchanged if it already has cfg's width.
  """
  if motion.shape[1] == cfg.csv_num_cols or not cfg.csv_source_robot:
    return motion
  src = load(cfg.csv_source_robot)
  if motion.shape[1] != src.csv_num_cols:
    return motion  # caller reports the width error
  import numpy as np  # pylint: disable=g-import-not-at-top
  out = np.zeros((motion.shape[0], cfg.csv_num_cols), dtype=motion.dtype)
  out[:, :7] = motion[:, :7]
  for i, j in enumerate(cfg.joint_names):
    if j in src.joint_names:  # joints the source lacks (R1 head) stay at 0
      out[:, 7 + i] = motion[:, 7 + src.joint_names.index(j)]
  return out


def check_against_playground(cfg: RobotConfig, tol: float = 1e-9) -> list[str]:
  """Compares the YAML with the Playground device module the env really uses.

  Returns a list of mismatches (empty = identical). Raises ImportError when
  mujoco_playground is not installed (call sites decide whether that is ok).
  """
  if not cfg.playground_device_module:
    return []
  apply_playground_env(cfg)
  dev = importlib.import_module(cfg.playground_device_module)
  from reaf.simulation.torch import mujoco_types  # pylint: disable=g-import-not-at-top

  errs = []
  if list(dev.JOINT_NAMES) != cfg.joint_names:
    errs.append("joint_names/order differ from the Playground")
    return errs  # per-joint comparisons are meaningless after this
  groups = getattr(dev, "G1_ACTUATOR_GROUPS", None) or getattr(
      dev, "ACTUATOR_GROUPS")
  kp, kd, eff = {}, {}, {}
  for g in groups:
    for n in mujoco_types.match_names(g.target_names_expr, dev.JOINT_NAMES):
      kp[n], kd[n], eff[n] = g.stiffness, g.damping, g.effort_limit
  if abs(getattr(dev, "CSV_ROOT_SCALE", 1.0) - cfg.csv_root_scale) > 1e-4:
    errs.append(f"motion_csv.root_scale {cfg.csv_root_scale} != Playground"
                f" CSV_ROOT_SCALE {getattr(dev, 'CSV_ROOT_SCALE', 1.0)}")
  pg = {
      "default_joint_pos": list(dev.KNEES_BENT_JOINT_POS),
      "action_scale": list(dev.ACTION_SCALE_VECTOR),
      "kp": [kp[n] for n in dev.JOINT_NAMES],
      "kd": [kd[n] for n in dev.JOINT_NAMES],
      "effort_limit": [eff[n] for n in dev.JOINT_NAMES],
  }
  for key, theirs in pg.items():
    ours = getattr(cfg, key)
    bad = [cfg.joint_names[i] for i, (a, b) in enumerate(zip(ours, theirs))
           if abs(a - b) > tol]
    if bad:
      errs.append(f"{key} differs for {bad}")
  if cfg.raw.get("root_body") and cfg.raw["root_body"] != dev.ROOT_BODY_NAME:
    errs.append(f"root_body {cfg.raw['root_body']} != {dev.ROOT_BODY_NAME}")
  if abs(cfg.raw.get("standing_root_height_m", dev.KNEES_BENT_ROOT_POS[2])
         - dev.KNEES_BENT_ROOT_POS[2]) > tol:
    errs.append("standing_root_height_m differs from KNEES_BENT_ROOT_POS z")
  if cfg.raw.get("playground_task_module"):
    task = importlib.import_module(cfg.raw["playground_task_module"])
    if abs(task._CONTROL_TIMESTEP - cfg.control_dt) > tol:  # pylint: disable=protected-access
      errs.append(f"control_hz {cfg.control_hz} != 1/{task._CONTROL_TIMESTEP}")  # pylint: disable=protected-access
    if abs(task._SIMULATION_TIMESTEP - float(cfg.raw["sim_dt_s"])) > tol:  # pylint: disable=protected-access
      errs.append("sim_dt_s differs from the task")
    if cfg.raw.get("anchor_body") and cfg.raw["anchor_body"] != task.ANCHOR_BODY_NAME:
      errs.append(f"anchor_body {cfg.raw['anchor_body']} != {task.ANCHOR_BODY_NAME}")
  return errs
