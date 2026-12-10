"""Benchmark G1 whole-body-tracking checkpoints: accuracy, smoothness, balance.

For every (push scale, checkpoint) pair this script runs `nworld` parallel
episodes of `episode_secs` seconds on the SAME reference motion and reports:

  * survival rate  : fraction of worlds that never triggered a termination
                     (anchor height / anchor orientation / end-effector height
                     checks defined in the env) -> "balance"
  * tracking error : mean over the episode, averaged over surviving worlds
                     (anchor pos / anchor rot / body pos / joint pos)  -> "accuracy"
  * action rate    : mean squared L2 difference between consecutive policy
                     actions (same definition as the env's action_rate_l2
                     reward; lower = smoother)                         -> "continuity"

Pushes use the env's own `PushRobotResetter` (root-velocity impulses every 1-3 s)
with the training `VELOCITY_RANGE` multiplied by a scale factor:
scale 1.0 = training level, > 1.0 = harder than training, 0 = no pushes.
The env is built with `play=True` (no observation noise, no random start), so
every checkpoint starts from frame 0 and sees the same push sequence (same seed).

Run with the repo's venv python, NOT `uv run` (see README), e.g.:

  ~/mujoco_playground/.venv/bin/python eval/benchmark.py \
    --motion=$HOME/g1_choreo_balance/motions/walk1_subject1.npz \
    --checkpoints=baseline=$HOME/g1_choreo_balance/ckpt/model_2999.pt \
    --push_scales=0,1,2 --repeats=10 --episode_secs=10 --out_dir=results/walk

On CPU the `cpp` backend runs ONE world at a time, so episodes come from
`--repeats` (each with its own seed). On a GPU machine use `--impl=warp
--device=cuda:0 --nworld=16` instead.

Nothing here modifies the mujoco_playground repo.
"""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import json
import math
import os
import time
from typing import Any, Callable

from absl import app
from absl import flags
from absl import logging
import numpy as np

# Heavy imports (torch / mujoco_playground) are done lazily so that the pure
# accounting code below can be unit-tested without the full simulator stack.
try:  # pragma: no cover - torch is always present in the real run.
  import torch
except ImportError:  # pragma: no cover
  torch = None

# Robot facts come from robots/<name>.yaml ($ROBOT, default g1_29).
import sys as _sys  # pylint: disable=g-import-not-at-top,wrong-import-position,wrong-import-order
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from robots import robot_config as _robot_config  # pylint: disable=g-import-not-at-top,wrong-import-position
_robot_config.apply_playground_env(_robot_config.load())  # before mujoco_playground imports

_ENV = flags.DEFINE_string(
    "env", _robot_config.load().env_id,
    "Registered env id (default: env_id of robots/$ROBOT.yaml, g1_29 ->"
    " G1WholeBodyTracking).")
_MOTION = flags.DEFINE_string(
    "motion", None, "Reference motion .npz (the one the checkpoints were trained on)."
)
_CHECKPOINTS = flags.DEFINE_list(
    "checkpoints",
    None,
    "Comma-separated checkpoints, each `label=path/to/model_N.pt` (or just a"
    " path; the label is then the file name).",
)
_PUSH_SCALES = flags.DEFINE_list(
    "push_scales",
    ["0", "0.5", "1", "1.5", "2", "3"],
    "Multipliers of the training VELOCITY_RANGE (1 = training level, 0 = none).",
)
_NWORLD = flags.DEFINE_integer(
    "nworld",
    16,
    "Parallel worlds per rollout. The CPU `cpp` backend supports only 1 world,"
    " so it is forced to 1 there (use --repeats to get more episodes).",
)
_REPEATS = flags.DEFINE_integer(
    "repeats",
    1,
    "Independent rollouts per setting, with seeds seed, seed+1, ... Total"
    " episodes per setting = nworld * repeats.",
)
_EPISODE_SECS = flags.DEFINE_float("episode_secs", 20.0, "Episode length (s).")
_SEED = flags.DEFINE_integer("seed", 0, "Seed (same push sequence per checkpoint).")
_DEVICE = flags.DEFINE_string("device", "cpu", "Torch device, e.g. cpu or cuda:0.")
_IMPL = flags.DEFINE_string(
    "impl",
    None,
    "Simulator backend: `cpp` (CPU) or `warp` (GPU). Default: cpp on cpu, warp"
    " otherwise. NOTE the repo's registry defaults to warp even on CPU.",
)
_NO_SE = flags.DEFINE_bool(
    "no_state_estimation",
    False,
    "Build the env with has_state_estimation=False (154-dim actor obs), for"
    " policies trained with NO_SE=1.",
)
_DR = flags.DEFINE_string(
    "dr",
    "",
    "Evaluate under domain randomization (pipeline/dr.py): 'robust' or a comma"
    " list of delay,gains,mass,friction,obsnoise. Default: none (old behaviour)."
    " Model terms are sampled per world from --seed, so checkpoints compared in"
    " one call see the same randomized robots.",
)
_SEAMS = flags.DEFINE_string(
    "seams",
    None,
    "Seams sidecar JSON (eval/seams.py) on the robot timeline. Adds seam"
    " metrics to results.csv and writes seams.csv.",
)
_OUT_DIR = flags.DEFINE_string("out_dir", "results", "Where CSV/JSON/PNGs go.")
_REPLOT_FROM = flags.DEFINE_string(
    "replot_from",
    None,
    "Path to an existing results.csv: only regenerate the figures (PNG + PDF)"
    " next to it, without running the simulator.",
)

# Per-episode MEAN tracking errors added to the env as extra metrics.
# name -> function name in mujoco_playground...tracking.mdp
_BENCH_METRICS = {
    "bench/err_anchor_pos": "metric_error_anchor_pos",
    "bench/err_anchor_rot": "metric_error_anchor_rot",
    "bench/err_body_pos": "metric_error_body_pos",
    "bench/err_joint_pos": "metric_error_joint_pos",
}


# ---------------------------------------------------------------------------
# Pure accounting code (no simulator needed; unit-tested).
# ---------------------------------------------------------------------------


def _np(x: Any) -> np.ndarray:
  """Converts a torch tensor / array-like to a numpy array."""
  if hasattr(x, "detach"):
    return x.detach().cpu().numpy()
  return np.asarray(x)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
  """95% Wilson score interval for a binomial proportion."""
  if n == 0:
    return (float("nan"), float("nan"))
  p = k / n
  denom = 1 + z * z / n
  centre = (p + z * z / (2 * n)) / denom
  half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
  return (max(0.0, centre - half), min(1.0, centre + half))


@dataclasses.dataclass
class RolloutResult:
  nworld: int
  survived: np.ndarray  # (nworld,) bool: never terminated before the timeout
  fail_step: np.ndarray  # (nworld,) int: first termination step, -1 if none
  action_rate: np.ndarray  # (nworld,) mean squared action diff, nan if no data
  metrics: dict[str, float]  # survivor-mean episode metrics (nan if no survivor)
  # Per-step (T, nworld) arrays, NaN where the world is no longer alive.
  # Only filled when rollout() gets a `tap` (seam metrics); None otherwise.
  step_err: np.ndarray | None = None
  step_arate: np.ndarray | None = None


def rollout(
    env: Any,
    policy: Callable[[Any], Any],
    max_steps: int,
    nworld: int,
    metric_keys: list[str],
    tap: Any = None,
) -> RolloutResult:
  """Runs one fixed-length evaluation and does the survival bookkeeping.

  `tap` (optional): an object whose `.last` holds the per-world body error of
  the step just taken (set by a metric hook, see _StepTap). When given, the
  per-step error and action-rate arrays are kept for the seam metrics.

  `env` is the RSL-RL VecEnv wrapper: `step()` auto-resets worlds that end, so
  a world that terminates early is simply marked as failed (first failure only)
  and ignored afterwards. Worlds that reach the timeout are done at the final
  step together, and the wrapper then logs the episode-mean metrics averaged
  over exactly those worlds.
  """
  obs, _ = env.reset()
  alive = np.ones(nworld, dtype=bool)
  fail_step = np.full(nworld, -1, dtype=np.int64)
  rate_sum = np.zeros(nworld)
  rate_n = np.zeros(nworld)
  prev = None
  metrics = {k: float("nan") for k in metric_keys}
  step_err = np.full((max_steps, nworld), np.nan) if tap is not None else None
  step_arate = np.full((max_steps, nworld), np.nan) if tap is not None else None
  ctx = torch.no_grad() if torch is not None else contextlib.nullcontext()

  for step in range(max_steps):
    with ctx:
      actions = policy(obs)
    a = _np(actions).astype(np.float64)
    if prev is not None:
      diff = np.sum((a - prev) ** 2, axis=-1)
      rate_sum += np.where(alive, diff, 0.0)
      rate_n += alive
      if step_arate is not None:
        step_arate[step] = np.where(alive, diff, np.nan)
    prev = a

    with ctx:
      obs, _, dones, extras = env.step(actions)

    done = _np(dones).astype(bool)
    if "time_outs" in extras:
      timed_out = _np(extras["time_outs"]).astype(bool)
    else:  # Fallback: anything ending on the last step counts as a timeout.
      timed_out = done if step == max_steps - 1 else np.zeros_like(done)
    failed_now = done & ~timed_out & alive
    fail_step[failed_now] = step
    alive &= ~failed_now
    if step_err is not None and getattr(tap, "last", None) is not None:
      # Error of the step just simulated; the failing step itself is excluded.
      step_err[step] = np.where(alive, _np(tap.last).astype(np.float64), np.nan)

    if step == max_steps - 1 and (done & timed_out & alive).any():
      log = extras.get("log", {})
      for k in metric_keys:
        key = f"Metrics/{k}"
        if key in log:
          metrics[k] = float(_np(log[key]))

  with np.errstate(invalid="ignore", divide="ignore"):
    action_rate = np.where(rate_n > 0, rate_sum / np.maximum(rate_n, 1), np.nan)
  return RolloutResult(nworld, alive.copy(), fail_step, action_rate, metrics,
                       step_err, step_arate)


def combine_results(results: list[RolloutResult]) -> RolloutResult:
  """Pools several rollouts (e.g. repeats with different seeds) into one.

  Per-episode arrays are concatenated. Episode-mean metrics are averaged across
  rollouts weighted by each rollout's number of surviving episodes, so the
  result is the mean over all surviving episodes.
  """
  survived = np.concatenate([r.survived for r in results])
  fail_step = np.concatenate([r.fail_step for r in results])
  action_rate = np.concatenate([r.action_rate for r in results])
  metrics: dict[str, float] = {}
  for key in results[0].metrics:
    num = den = 0.0
    for r in results:
      v, w = r.metrics.get(key, float("nan")), int(r.survived.sum())
      if not math.isnan(v) and w > 0:
        num += v * w
        den += w
    metrics[key] = num / den if den else float("nan")
  step_err = step_arate = None
  if all(r.step_err is not None for r in results):
    step_err = np.concatenate([r.step_err for r in results], axis=1)
    step_arate = np.concatenate([r.step_arate for r in results], axis=1)
  return RolloutResult(len(survived), survived, fail_step, action_rate, metrics,
                       step_err, step_arate)


def summarize(
    res: RolloutResult, control_dt: float, max_steps: int
) -> dict[str, float]:
  """Collapses a RolloutResult into one CSV row (without labels)."""
  n_ok = int(res.survived.sum())
  lo, hi = wilson_interval(n_ok, res.nworld)
  failed = res.fail_step[res.fail_step >= 0]
  row: dict[str, float] = {
      "n_episodes": res.nworld,
      "survival_rate": n_ok / res.nworld,
      "survival_ci_low": lo,
      "survival_ci_high": hi,
      "mean_fail_time_s": (
          float(failed.mean() * control_dt) if failed.size else float("nan")
      ),
      "episode_secs": max_steps * control_dt,
      "action_rate": (
          float(np.nanmean(res.action_rate[res.survived]))
          if n_ok
          else float("nan")
      ),
  }
  row.update(res.metrics)
  return row


def episode_rows(
    label: str, scale: float, results: list[RolloutResult], metric_keys: list[str]
) -> list[dict[str, Any]]:
  """One row per single-world rollout (CPU path), for paired comparisons."""
  rows = []
  for rep, r in enumerate(results):
    if r.nworld != 1:
      return []  # Per-episode metrics only exist with one world per rollout.
    row: dict[str, Any] = {
        "label": label,
        "push_scale": scale,
        "rep": rep,
        "survived": int(bool(r.survived[0])),
        "action_rate": float(r.action_rate[0]),
    }
    for k in metric_keys:
      row[k] = r.metrics.get(k, float("nan"))
    rows.append(row)
  return rows


def paired_summary(
    ep_rows: list[dict[str, Any]], labels: list[str]
) -> list[dict[str, Any]]:
  """Means over the episodes (seeds) on which EVERY label survived.

  Comparing two checkpoints on their own survivors favors the one that fails on
  the hard seeds. Here each push scale uses only the repeats `rep` that all
  `labels` survived, so the compared errors come from identical episodes.
  """
  out: list[dict[str, Any]] = []
  scales = sorted({float(r["push_scale"]) for r in ep_rows})
  for scale in scales:
    by_label = {
        lab: {
            int(r["rep"]): r
            for r in ep_rows
            if r["label"] == lab and float(r["push_scale"]) == scale
        }
        for lab in labels
    }
    if any(not v for v in by_label.values()):
      continue
    common = set.intersection(*[
        {rep for rep, r in v.items() if int(r["survived"]) == 1}
        for v in by_label.values()
    ])
    total = len(set.intersection(*[set(v) for v in by_label.values()]))
    for lab in labels:
      row: dict[str, Any] = {
          "label": lab,
          "push_scale": scale,
          "n_total": total,
          "n_paired": len(common),
      }
      keys = [
          k for k in next(iter(by_label[lab].values()))
          if k not in ("label", "push_scale", "rep", "survived")
      ]
      for k in keys:
        vals = [float(by_label[lab][rep][k]) for rep in sorted(common)]
        row[k] = float(np.mean(vals)) if vals else float("nan")
      out.append(row)
  return out


# ---------------------------------------------------------------------------
# Simulator-dependent code.
# ---------------------------------------------------------------------------


def _parse_checkpoints(items: list[str]) -> list[tuple[str, str]]:
  out = []
  for it in items:
    if "=" in it:
      label, path = it.split("=", 1)
    else:
      label, path = os.path.basename(it), it
    out.append((label, os.path.expanduser(path)))
  return out


class _StepTap:
  """Keeps the latest per-world value of a metric function.

  The env evaluates every metric once per control step; wrapping the body
  error metric lets the rollout read the per-step value (the env itself only
  reports episode means).
  """

  def __init__(self):
    self.last = None

  def hook(self, fn: Callable[..., Any]) -> Callable[..., Any]:
    def _f(features, **kw):
      v = fn(features, **kw)
      self.last = v.detach()
      return v
    return _f


def _dr_module() -> Any:
  """pipeline/dr.py (imported lazily: pipeline/ is not a package)."""
  pdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline")
  if pdir not in _sys.path:
    _sys.path.insert(0, pdir)
  import dr  # pylint: disable=g-import-not-at-top
  return dr


def _seams_module() -> Any:
  import seams  # eval/seams.py, same folder  # pylint: disable=g-import-not-at-top
  return seams


def _build_env(
    entry: Any,
    nworld: int,
    device_str: str,
    impl: str,
    motion: str,
    episode_secs: float,
    push_scale: float,
    *,
    dr_components: tuple[str, ...] = (),
    tap: Any = None,
) -> Any:
  """Builds the tracking env (play mode) and injects scaled pushes + metrics.

  dr_components: pipeline/dr.py components applied on top (default none).
  tap: a _StepTap that receives the per-step body error (seam metrics).
  """
  from mujoco_playground.tasks.whole_body.tracking import mdp  # pylint: disable=g-import-not-at-top
  from mujoco_playground.tasks.whole_body.tracking import reset as wb_reset  # pylint: disable=g-import-not-at-top
  from mujoco_playground.tasks.whole_body.tracking import task as wb_task  # pylint: disable=g-import-not-at-top
  from reaf.simulation.torch import flat_scene  # pylint: disable=g-import-not-at-top

  # Guard: export_policy.py imports this builder without parsing our flags.
  no_se = flags.FLAGS.is_parsed() and _NO_SE.value
  extra = {"has_state_estimation": False} if no_se else {}
  cfg = entry.env_cfg_fn(
      trajectory_path=motion,
      episode_length_secs=episode_secs,
      play=True,  # no obs noise, no pushes, no RSI -> start at frame 0.
      enable_ghost=False,
      **extra,
  )
  cfg.sim.nworld = nworld
  cfg.sim.xpu_device = device_str
  cfg.sim.impl = impl

  for name, fn_name in _BENCH_METRICS.items():
    cfg.task_layer.metrics[name] = flat_scene.Metric(
        getattr(mdp, fn_name), reduce="mean"
    )

  if tap is not None:
    cfg.task_layer.metrics["bench/_tap_body_pos"] = flat_scene.Metric(
        tap.hook(mdp.metric_error_body_pos), reduce="mean"
    )
  # $DR_CONTRACT: low-pass / target clamp the POLICY was trained with
  # (pipeline/dr.py CONTRACT). They are part of the policy, not of the test,
  # so every eval, render and export of that policy applies them.
  dr_mod = _dr_module()
  comps = dr_mod.parse_spec(
      ",".join([*dr_components, os.environ.get("DR_CONTRACT", "")]))
  if comps:
    dr_mod.apply(cfg, comps)

  if push_scale > 0:
    scaled = {
        k: (lo * push_scale, hi * push_scale)
        for k, (lo, hi) in wb_task.VELOCITY_RANGE.items()
    }
    cfg.resetters["push_robot"] = flat_scene.Component(
        wb_reset.PushRobotResetter,
        velocity_range=scaled,
        interval_range_s=(1.0, 3.0),
        control_timestep=cfg.sim.control_timestep,
    )
  return flat_scene.build_env(cfg)


def _write_csv(path: str, rows: list[dict[str, Any]]) -> None:
  if not rows:
    return
  keys: list[str] = []
  for r in rows:
    for k in r:
      if k not in keys:
        keys.append(k)
  with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)


_PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
_MARKERS = ["o", "s", "^", "D", "v", "P"]
_LINESTYLES = ["-", "--", "-.", ":"]
_TNR_FILES = ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf")


def _setup_style() -> None:
  """Publication style: Times New Roman (Windows copy is used under WSL)."""
  import matplotlib  # pylint: disable=g-import-not-at-top
  from matplotlib import font_manager  # pylint: disable=g-import-not-at-top

  for d in (
      "/mnt/c/Windows/Fonts",
      os.path.expanduser("~/.fonts"),
      os.path.expanduser("~/.local/share/fonts"),
  ):
    if not os.path.isdir(d):
      continue
    for name in os.listdir(d):
      if name.lower() in _TNR_FILES:
        try:
          font_manager.fontManager.addfont(os.path.join(d, name))
        except Exception:  # pylint: disable=broad-except
          pass
  if not any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist):
    logging.warning(
        "Times New Roman not found; falling back to a similar serif font."
        " (Under WSL it is read from /mnt/c/Windows/Fonts.)"
    )
  matplotlib.rcParams.update({
      "font.family": "serif",
      "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
      "mathtext.fontset": "stix",
      "font.size": 11,
      "axes.labelsize": 12,
      "xtick.labelsize": 10,
      "ytick.labelsize": 10,
      "legend.fontsize": 10,
      "axes.spines.top": False,
      "axes.spines.right": False,
      "axes.grid": True,
      "grid.color": "#cccccc",
      "grid.linestyle": ":",
      "grid.linewidth": 0.6,
      "axes.axisbelow": True,
      "figure.facecolor": "white",
      "axes.facecolor": "white",
      "savefig.dpi": 300,
      "pdf.fonttype": 42,
  })


def _read_csv(path: str) -> list[dict[str, Any]]:
  rows = []
  with open(path, newline="") as f:
    for r in csv.DictReader(f):
      out: dict[str, Any] = {}
      for k, v in r.items():
        try:
          out[k] = float(v)
        except (TypeError, ValueError):
          out[k] = v
      rows.append(out)
  return rows


def _save(fig: Any, out_dir: str, stem: str) -> None:
  import matplotlib.pyplot as plt  # pylint: disable=g-import-not-at-top

  fig.savefig(os.path.join(out_dir, stem + ".png"), bbox_inches="tight")
  fig.savefig(os.path.join(out_dir, stem + ".pdf"), bbox_inches="tight")
  plt.close(fig)


def _plot(rows: list[dict[str, Any]], out_dir: str) -> None:
  """Writes survival_vs_push and tracking_vs_push as PNG (300 dpi) + PDF."""
  import matplotlib  # pylint: disable=g-import-not-at-top

  matplotlib.use("Agg")
  _setup_style()
  import matplotlib.pyplot as plt  # pylint: disable=g-import-not-at-top

  labels = list(dict.fromkeys(r["label"] for r in rows))
  n_eps = rows[0].get("n_episodes")
  note = (
      f"n = {int(n_eps)} episodes per point."
      if isinstance(n_eps, (int, float)) and not math.isnan(n_eps)
      else ""
  )
  xlabel = r"Push scale ($\times$ training velocity range)"

  def style(i: int) -> dict[str, Any]:
    return dict(
        color=_PALETTE[i % len(_PALETTE)],
        marker=_MARKERS[i % len(_MARKERS)],
        linestyle=_LINESTYLES[i % len(_LINESTYLES)],
        linewidth=1.6,
        markersize=6,
        markerfacecolor="white",
        markeredgewidth=1.4,
    )

  def series(label: str, key: str):
    rs = sorted(
        (r for r in rows if r["label"] == label), key=lambda r: r["push_scale"]
    )
    return [r["push_scale"] for r in rs], [r.get(key, float("nan")) for r in rs], rs

  # (1) Survival with 95% Wilson intervals.
  fig, ax = plt.subplots(figsize=(5.2, 3.6))
  for i, lab in enumerate(labels):
    x, y, rs = series(lab, "survival_rate")
    # At push scale 0 every episode is identical (fixed start, no noise), so
    # an interval over episodes is meaningless: draw no error bar there.
    lo = [0.0 if r["push_scale"] == 0 else yy - r["survival_ci_low"] for yy, r in zip(y, rs)]
    hi = [0.0 if r["push_scale"] == 0 else r["survival_ci_high"] - yy for yy, r in zip(y, rs)]
    ax.errorbar(x, y, yerr=[lo, hi], capsize=3, label=lab, **style(i))
  ax.axvline(1.0, color="#777777", ls="--", lw=0.9)
  ax.text(1.02, 0.04, "training level", color="#555555", fontsize=9, style="italic")
  ax.set_xlabel(xlabel)
  ax.set_ylabel("Survival rate")
  ax.set_ylim(-0.02, 1.05)
  ax.legend(frameon=False, loc="lower left")
  fig.text(0.01, -0.02, "Error bars: 95% Wilson interval (none at 0x: deterministic). " + note, fontsize=8, style="italic")
  fig.tight_layout()
  _save(fig, out_dir, "survival_vs_push")

  # (2) Tracking error and smoothness (surviving episodes only).
  panels = [
      ("bench/err_body_pos", "Body position error (m)"),
      ("bench/err_joint_pos", "Joint position error (rad)"),
      ("bench/err_anchor_pos", "Anchor position error (m)"),
      ("action_rate", "Action rate (mean squared $L_2$)"),
  ]
  fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.8))
  for k, (ax, (key, ylabel)) in enumerate(zip(axes.ravel(), panels)):
    for i, lab in enumerate(labels):
      x, y, _ = series(lab, key)
      ax.plot(x, y, label=lab, **style(i))
    ax.axvline(1.0, color="#777777", ls="--", lw=0.9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.text(-0.17, 1.05, f"({'abcd'[k]})", transform=ax.transAxes, fontweight="bold")
  axes[0, 0].legend(frameon=False)
  fig.text(
      0.01, -0.01,
      "Surviving episodes only (lower is better). " + note,
      fontsize=8, style="italic",
  )
  fig.tight_layout()
  _save(fig, out_dir, "tracking_vs_push")


def main(argv: list[str]) -> None:
  del argv
  if _REPLOT_FROM.value:
    path = os.path.expanduser(_REPLOT_FROM.value)
    _plot(_read_csv(path), os.path.dirname(os.path.abspath(path)))
    logging.info("Figures regenerated next to %s", path)
    return
  if not _MOTION.value or not _CHECKPOINTS.value:
    raise app.UsageError("--motion and --checkpoints are required.")
  from mujoco_playground._src import xpu  # pylint: disable=g-import-not-at-top
  from mujoco_playground._src.rl import env_registry  # pylint: disable=g-import-not-at-top
  from mujoco_playground._src.rl.rsl_rl import checkpoint  # pylint: disable=g-import-not-at-top
  from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper  # pylint: disable=g-import-not-at-top
  from rsl_rl import runners as rsl_runners  # pylint: disable=g-import-not-at-top

  motion = os.path.expanduser(_MOTION.value)
  if not os.path.exists(motion):
    raise FileNotFoundError(f"Motion file not found: {motion}")
  ckpts = _parse_checkpoints(_CHECKPOINTS.value)
  for _, p in ckpts:
    if not os.path.exists(p):
      raise FileNotFoundError(f"Checkpoint not found: {p}")
  scales = [float(s) for s in _PUSH_SCALES.value]
  os.makedirs(_OUT_DIR.value, exist_ok=True)

  device_str = xpu.resolve_device(_DEVICE.value)
  impl = _IMPL.value or ("cpp" if str(device_str).startswith("cpu") else "warp")
  nworld = _NWORLD.value
  if impl == "cpp" and nworld != 1:
    logging.warning(
        "impl=cpp supports only 1 world; using nworld=1 with repeats=%d."
        " (Pass --repeats=N for N episodes per setting.)",
        _REPEATS.value,
    )
    nworld = 1
  entry = env_registry.get(_ENV.value)
  agent_cfg = entry.runner_cfg
  agent_cfg.nworld = nworld
  metric_keys = list(_BENCH_METRICS)
  dr_comps = _dr_module().parse_spec(_DR.value)
  dr_label = _dr_module().label(dr_comps)
  seam_times, seam_win = ([], 0.0)
  if _SEAMS.value:
    seam_times, seam_win = _seams_module().load(os.path.expanduser(_SEAMS.value))
  seam_rows: list[dict[str, Any]] = []

  rows: list[dict[str, Any]] = []
  ep_rows: list[dict[str, Any]] = []
  t0 = time.time()
  for scale in scales:
    logging.info("=== push scale %.2f: building env (impl=%s)", scale, impl)
    torch.manual_seed(_SEED.value)
    tap = _StepTap() if _SEAMS.value else None
    env = _build_env(
        entry, nworld, device_str, impl, motion, _EPISODE_SECS.value, scale,
        dr_components=dr_comps, tap=tap,
    )
    vec = vecenv_wrapper.RslRlVecEnvWrapper(
        env,
        clip_actions=agent_cfg.clip_actions,
        cfg=entry.runner_cfg.vecenv_wrapper_cfg,
    )
    runner = rsl_runners.OnPolicyRunner(
        vec, dataclasses.asdict(agent_cfg), device=device_str
    )
    max_steps = int(vec.max_episode_length)
    control_dt = float(env.device_layer.control_timestep)

    for label, path in ckpts:
      runner.load(checkpoint.read_checkpoint(path), map_location=device_str)
      policy = runner.get_inference_policy(device=device_str)
      results = []
      for rep in range(_REPEATS.value):
        seed = _SEED.value + rep
        torch.manual_seed(seed)  # same push sequence for every checkpoint.
        vec.seed(seed)
        results.append(
            rollout(vec, policy, max_steps, nworld, metric_keys, tap=tap))
      ep_rows.extend(episode_rows(label, scale, results, metric_keys))
      res = combine_results(results)
      row = {
          "label": label,
          "checkpoint": path,
          "motion": os.path.basename(motion),
          "push_scale": scale,
          "seed": _SEED.value,
          "impl": impl,
          "dr": dr_label,
      }
      row.update(summarize(res, control_dt, max_steps))
      if tap is not None and res.step_err is not None:
        seam_sum, per_seam = _seams_module().seam_metrics(
            res.step_err, res.step_arate, res.fail_step, control_dt,
            seam_times, seam_win)
        row.update(seam_sum)
        for p in per_seam:
          seam_rows.append({"label": label, "push_scale": scale, **p})
      rows.append(row)
      logging.info(
          "[%s] scale=%.2f survival=%.2f body_err=%.4f action_rate=%.3f (%.0fs)",
          label,
          scale,
          row["survival_rate"],
          row.get("bench/err_body_pos", float("nan")),
          row["action_rate"],
          time.time() - t0,
      )
    vec.close()
    # Save after every scale so a crash does not lose finished settings.
    _write_csv(os.path.join(_OUT_DIR.value, "results.csv"), rows)
    if seam_rows:
      _write_csv(os.path.join(_OUT_DIR.value, "seams.csv"), seam_rows)
    if ep_rows:
      _write_csv(os.path.join(_OUT_DIR.value, "episodes.csv"), ep_rows)
      if len(ckpts) > 1:
        _write_csv(
            os.path.join(_OUT_DIR.value, "paired.csv"),
            paired_summary(ep_rows, [lab for lab, _ in ckpts]),
        )

  _plot(rows, _OUT_DIR.value)
  with open(os.path.join(_OUT_DIR.value, "run_info.json"), "w") as f:
    json.dump(
        {
            "flags": {
                "env": _ENV.value,
                "motion": motion,
                "checkpoints": ckpts,
                "push_scales": scales,
                "nworld": nworld,
                "repeats": _REPEATS.value,
                "episode_secs": _EPISODE_SECS.value,
                "seed": _SEED.value,
                "device": str(device_str),
                "impl": impl,
                "dr": _dr_module().describe(dr_comps),
                "seams": _SEAMS.value,
            },
            "wall_time_s": time.time() - t0,
        },
        f,
        indent=2,
    )
  logging.info("Done. Results in %s", _OUT_DIR.value)


if __name__ == "__main__":
  app.run(main)
