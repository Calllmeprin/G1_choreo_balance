"""Safety checks: rollout logs -> PASS / FAIL / WARN / INFO per check.

Each check is a function registered with @check("name"). It gets the scenario's
rollout logs (one per seed), the merged thresholds and the robot profile, and
returns a list of Result. Teammates can add checks in their own module:

    from tools.safety.checks import check, Result
    @check("my_check")
    def my_check(logs, thr, prof):
      worst = max(...)
      return [Result.gate("my_check", worst, thr.get("my_max"), "<=", "unit")]

and import that module before calling run_checks() (or list it in
--plugins on the CLI). Nothing here needs MuJoCo, so checks can be unit-tested
on synthetic logs.
"""

from __future__ import annotations

import dataclasses
from typing import Callable

import numpy as np

# ============================================================================
# Result type.
# ============================================================================
@dataclasses.dataclass
class Result:
  name: str
  status: str            # PASS / FAIL / INFO (WARN is set later for optional scenarios)
  value: float | None
  limit: float | None
  op: str                # "<=" or ">=" (how value is compared with limit)
  unit: str = ""
  detail: str = ""

  @staticmethod
  def gate(name, value, limit, op, unit="", detail="") -> "Result":
    """PASS/FAIL if a limit is set, INFO if limit is None."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
      return Result(name, "INFO", None, limit, op, unit, detail or "no data")
    if limit is None:
      return Result(name, "INFO", float(value), None, op, unit, detail)
    ok = value <= limit if op == "<=" else value >= limit
    return Result(name, "PASS" if ok else "FAIL", float(value), float(limit),
                  op, unit, detail)


CHECKS: dict[str, Callable] = {}


def check(name: str):
  """Decorator: registers a check under `name` (later registration wins)."""
  def deco(fn):
    CHECKS[name] = fn
    return fn
  return deco


# ============================================================================
# Helpers.
# ============================================================================
def _arr(log, key):
  return log.arrays()[key]


def _worst(values, mode="max"):
  vals = [v for v in values if v is not None and not np.isnan(v)]
  if not vals:
    return None
  return max(vals) if mode == "max" else min(vals)


def _joint_names(prof, idx):
  return prof["joints"][int(idx)] if idx is not None else ""


# ============================================================================
# Checks.
# ============================================================================
@check("survival")
def _survival(logs, thr, prof, scenario=None):
  n_ok = sum(not l.fell for l in logs)
  rate = n_ok / len(logs)
  reasons = "; ".join(f"seed {l.seed}: {l.fall_reason}" for l in logs if l.fell)
  return [Result.gate("survival_rate", rate,
                      (scenario or {}).get("min_survival", 1.0), ">=", "",
                      f"{n_ok}/{len(logs)} survived" + (f" ({reasons})" if reasons else ""))]


@check("nonfinite")
def _nonfinite(logs, thr, prof, scenario=None):
  n = sum(l.nonfinite for l in logs)
  where = "; ".join(l.nonfinite_where for l in logs if l.nonfinite_where)
  return [Result.gate("nonfinite_count", n, thr.get("nonfinite_max", 0), "<=", "", where)]


@check("joint_limits")
def _joint_limits(logs, thr, prof, scenario=None):
  lim = np.array(prof["limits"], float)
  soft = np.array(prof["soft_limits"], float)
  margins, soft_fracs, tgt_fracs, details, tgt_det = [], [], [], [], ""

  tol = thr.get("target_beyond_limit_tol_rad", 0.05)
  for l in logs:
    q, tg = _arr(l, "q"), _arr(l, "target")
    if q.size == 0:
      continue
    # margin to the hard stop per joint (negative = past it)
    m = np.minimum(q - lim[:, 0], lim[:, 1] - q)
    j = int(np.argmin(m.min(axis=0)))
    margins.append(float(m.min()))
    details.append(f"{_joint_names(prof, j)} {m.min():+.3f}")
    # outside the soft (90 %) range
    out = (q < soft[:, 0]) | (q > soft[:, 1])
    soft_fracs.append(float(out.any(axis=1).mean()))
    # PD target beyond the hard range
    if tg.size:
      beyond = (tg < lim[:, 0] - tol) | (tg > lim[:, 1] + tol)
      frac = float(beyond.any(axis=1).mean())
      if not tgt_fracs or frac > max(tgt_fracs):
        over = np.maximum(tg - lim[:, 1], lim[:, 0] - tg)
        jt = int(np.argmax(beyond.mean(axis=0)))
        tgt_det = f"mostly {_joint_names(prof, jt)}, up to {over[:, jt].max():.2f} rad past"
      tgt_fracs.append(frac)
  worst_i = int(np.argmin(margins)) if margins else 0
  return [
      Result.gate("joint_limit_margin_min", _worst(margins, "min"),
                  thr.get("joint_limit_margin_min_rad"), ">=", "rad",
                  details[worst_i] if details else ""),
      Result.gate("soft_limit_frac", _worst(soft_fracs),
                  thr.get("soft_limit_frac_max"), "<=", "frac"),
      Result.gate("target_beyond_limit_frac", _worst(tgt_fracs),
                  thr.get("target_beyond_limit_frac_max"), "<=", "frac", tgt_det),
  ]


@check("torque")
def _torque(logs, thr, prof, scenario=None):
  eff = np.array(prof["effort_limit_Nm"], float)
  sat_ratio = thr.get("torque_sat_ratio", 0.98)
  fracs, peaks, d_frac, d_peak = [], [], "", ""
  for l in logs:
    tau = _arr(l, "tau")
    if tau.size == 0:
      continue
    ratio = np.abs(tau) / eff
    per_joint = (ratio >= sat_ratio).mean(axis=0)
    j = int(np.argmax(per_joint))
    if not fracs or per_joint[j] > max(fracs):
      d_frac = f"{_joint_names(prof, j)}"
    fracs.append(float(per_joint[j]))
    jp = int(np.argmax(ratio.max(axis=0)))
    if not peaks or ratio.max() > max(peaks):
      d_peak = f"{_joint_names(prof, jp)} {np.abs(tau[:, jp]).max():.1f}/{eff[jp]:.0f} Nm"
    peaks.append(float(ratio.max()))
  return [
      Result.gate("torque_sat_frac", _worst(fracs), thr.get("torque_sat_frac_max"),
                  "<=", "frac", d_frac),
      Result.gate("torque_peak_ratio", _worst(peaks), thr.get("torque_peak_ratio_max"),
                  "<=", "x effort", d_peak),
  ]


@check("joint_velocity")
def _joint_velocity(logs, thr, prof, scenario=None):
  vals, det = [], ""
  for l in logs:
    qd = np.abs(_arr(l, "qd"))
    if qd.size == 0:
      continue
    j = int(np.argmax(qd.max(axis=0)))
    if not vals or qd.max() > max(vals):
      det = _joint_names(prof, j)
    vals.append(float(qd.max()))
  return [Result.gate("joint_vel_max", _worst(vals), thr.get("joint_vel_max_rad_s"),
                      "<=", "rad/s", det)]


@check("action_smoothness")
def _action_smoothness(logs, thr, prof, scenario=None):
  scale = np.array(prof["action_scale"], float)
  rate_max, rate_rms, jerk_max, abs_max = [], [], [], []
  det_rate, det_jerk = "", ""
  for l in logs:
    a = _arr(l, "action")
    if a.shape[0] < 3:
      continue
    tgt = a * scale                       # PD target offset in rad
    d1 = np.diff(tgt, axis=0)
    d2 = np.diff(tgt, n=2, axis=0)
    j1, j2 = int(np.argmax(np.abs(d1).max(0))), int(np.argmax(np.abs(d2).max(0)))
    if not rate_max or np.abs(d1).max() > max(rate_max):
      det_rate = _joint_names(prof, j1)
    if not jerk_max or np.abs(d2).max() > max(jerk_max):
      det_jerk = _joint_names(prof, j2)
    rate_max.append(float(np.abs(d1).max()))
    rate_rms.append(float(np.sqrt((d1 ** 2).mean())))
    jerk_max.append(float(np.abs(d2).max()))
    abs_max.append(float(np.abs(a).max()))
  return [
      Result.gate("action_rate_max", _worst(rate_max), thr.get("action_rate_max_rad"),
                  "<=", "rad/step", det_rate),
      Result.gate("action_rate_rms", _worst(rate_rms), thr.get("action_rate_rms_max_rad"),
                  "<=", "rad/step"),
      Result.gate("action_jerk_max", _worst(jerk_max), thr.get("action_jerk_max_rad"),
                  "<=", "rad/step^2", det_jerk),
      Result.gate("action_abs_max", _worst(abs_max), thr.get("action_abs_max"), "<=", ""),
  ]


@check("startup_jump")
def _startup_jump(logs, thr, prof, scenario=None):
  """Largest PD-target jump in the first `startup_jump_window_s` (Prince).

  Includes the very first jump, from the start pose (q at t=0) to the first
  commanded target, which action_rate_max does not see.
  """
  default = np.asarray(prof["default_pose"]["joint_pos"], float)
  scale = np.asarray(prof["action_scale"], float)
  vals, det = [], ""
  for l in logs:
    a = _arr(l, "action")
    q0 = getattr(l, "q0", None)
    if a.size == 0 or q0 is None:
      continue
    n = max(1, int(np.ceil(thr.get("startup_jump_window_s", 0.1) / l.ctrl_dt - 1e-9)))
    tg = np.vstack([np.asarray(q0, float)[None], default + scale * a[:n]])
    d = np.abs(np.diff(tg, axis=0))
    j = int(np.argmax(d.max(axis=0)))
    if not vals or d.max() > max(vals):
      det = f"{_joint_names(prof, j)} at step {int(np.argmax(d[:, j]))}"
    vals.append(float(d.max()))
  return [Result.gate("startup_jump_max", _worst(vals), thr.get("startup_jump_max_rad"),
                      "<=", "rad/step", det)]


@check("posture")
def _posture(logs, thr, prof, scenario=None):
  # Only rollouts that did not fall: a fall is already counted by survival.
  ok = [l for l in logs if not l.fell] or logs
  tilt = [float(_arr(l, "tilt_deg").max()) for l in ok if len(l.tilt_deg)]
  z = [float(_arr(l, "base_z").min()) for l in ok if len(l.base_z)]
  return [
      Result.gate("tilt_max", _worst(tilt), thr.get("tilt_max_deg"), "<=", "deg"),
      Result.gate("base_height_min", _worst(z, "min"), thr.get("base_height_min_m"),
                  ">=", "m"),
  ]


@check("contacts")
def _contacts(logs, thr, prof, scenario=None):
  self_f, ground_f, pairs, bodies = [], [], set(), set()
  for l in logs:
    s, g = _arr(l, "self_contacts"), _arr(l, "nonfoot_ground")
    if s.size == 0:
      continue
    # The last control step of a fallen rollout is the fall itself: drop it.
    cut = len(s) - (int(round(l.ctrl_dt / l.sim_dt)) if l.fell else 0)
    self_f.append(float((s[:cut] > 0).mean()) if cut > 0 else 0.0)
    ground_f.append(float((g[:cut] > 0).mean()) if cut > 0 else 0.0)
    pairs |= l.self_pairs
    bodies |= l.nonfoot_bodies
  return [
      Result.gate("self_collision_frac", _worst(self_f),
                  thr.get("self_collision_frac_max"), "<=", "frac",
                  ", ".join("-".join(p) for p in sorted(pairs)[:4])),
      Result.gate("nonfoot_ground_frac", _worst(ground_f),
                  thr.get("nonfoot_ground_frac_max"), "<=", "frac",
                  ", ".join(sorted(bodies)[:4])),
  ]


@check("tracking")
def _tracking(logs, thr, prof, scenario=None):
  ok = [l for l in logs if not l.fell and len(l.torso_err)] or \
       [l for l in logs if len(l.torso_err)]
  mean = [float(np.mean(l.torso_err)) for l in ok]
  mx = [float(np.max(l.torso_err)) for l in ok]
  return [
      Result.gate("torso_err_mean", _worst(mean), thr.get("torso_err_mean_max_m"),
                  "<=", "m"),
      Result.gate("torso_err_max", _worst(mx), thr.get("torso_err_max_m"), "<=", "m"),
  ]


@check("drift")
def _drift(logs, thr, prof, scenario=None):
  """Where the robot ends up on the floor (stage space).

  drift = pelvis xy distance from the reference pelvis xy (the dance moving
  the robot somewhere it was not choreographed to go: into the stage edge,
  the audience, another robot). travel = pelvis xy distance from where it
  started (needs the stage size; INFO until the organizers give it).
  """
  ok = [l for l in logs if not l.fell and len(l.xy_err)] or \
       [l for l in logs if len(l.xy_err)]
  drift = [float(np.max(l.xy_err)) for l in ok]
  end = [float(l.xy_err[-1]) for l in ok]
  travel = [float(np.max(l.travel)) for l in ok]
  return [
      Result.gate("drift_xy_max", _worst(drift), thr.get("drift_xy_max_m"), "<=", "m"),
      Result.gate("drift_xy_end", _worst(end), thr.get("drift_xy_end_max_m"), "<=", "m"),
      Result.gate("travel_max", _worst(travel), thr.get("stage_radius_m"), "<=", "m"),
  ]


# ============================================================================
# Runner.
# ============================================================================
def run_checks(logs, thr, prof, scenario, required: bool,
               warn_only: list | None = None) -> list:
  """All registered checks; FAIL becomes WARN for optional scenarios.

  warn_only: result names (e.g. "action_rate_max") whose FAIL is only a WARN
  (a threshold profile's warning level, e.g. Prince's target-jump check).
  Defaults to the scenario's own `warn_only` list.
  """
  if warn_only is None:
    warn_only = (scenario or {}).get("warn_only") or []
  out = []
  for fn in CHECKS.values():
    out.extend(fn(logs, thr, prof, scenario))
  for r in out:
    if r.status == "FAIL" and (not required or r.name in warn_only):
      r.status = "WARN"
  return out
