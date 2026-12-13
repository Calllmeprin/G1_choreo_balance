"""Unit tests for the accounting logic of benchmark.py (no simulator needed).

Run:  ~/mujoco_playground/.venv/bin/python -m pytest eval/test_benchmark_logic.py -v
"""

import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark  # pylint: disable=g-import-not-at-top

MAX_STEPS = 10


class FakeEnv:
  """Mimics RslRlVecEnvWrapper.step() outputs for 4 worlds.

  world 0: terminates at step 3 and again at step 6 (auto-reset in between)
  world 1: survives to the timeout
  world 2: terminates exactly on the last step (counts as a failure)
  world 3: survives to the timeout
  """

  def __init__(self, with_time_outs=True):
    self.t = -1
    self.with_time_outs = with_time_outs

  def reset(self):
    self.t = -1
    return "obs0", {}

  def step(self, actions):
    del actions
    self.t += 1
    done = np.zeros(4, dtype=np.int64)
    time_out = np.zeros(4, dtype=bool)
    if self.t in (3, 6):
      done[0] = 1
    if self.t == MAX_STEPS - 1:
      done[[1, 2, 3]] = 1
      time_out[[1, 3]] = True
    extras = {"log": {}}
    if self.with_time_outs:
      extras["time_outs"] = time_out
    if self.t == MAX_STEPS - 1:
      extras["log"]["Metrics/bench/err_body_pos"] = np.array(0.1)
    return f"obs{self.t + 1}", np.zeros(4), done, extras


class FakePolicy:
  """action_t = t * ones(3): consecutive diff has squared L2 = 3 per step."""

  def __init__(self):
    self.t = -1

  def __call__(self, obs):
    del obs
    self.t += 1
    return np.full((4, 3), float(self.t))


def test_rollout_survival_and_metrics():
  res = benchmark.rollout(
      FakeEnv(), FakePolicy(), MAX_STEPS, 4, ["bench/err_body_pos", "bench/err_joint_pos"]
  )
  assert res.survived.tolist() == [False, True, False, True]
  # First failure only: world 0 keeps its step-3 failure despite failing again.
  assert res.fail_step.tolist() == [3, -1, 9, -1]
  assert math.isclose(res.metrics["bench/err_body_pos"], 0.1, rel_tol=1e-6)
  assert math.isnan(res.metrics["bench/err_joint_pos"])  # never logged
  assert np.allclose(res.action_rate[res.survived], 3.0)


def test_summarize():
  res = benchmark.rollout(FakeEnv(), FakePolicy(), MAX_STEPS, 4, ["bench/err_body_pos"])
  row = benchmark.summarize(res, control_dt=0.02, max_steps=MAX_STEPS)
  assert row["survival_rate"] == 0.5
  assert math.isclose(row["mean_fail_time_s"], (3 + 9) / 2 * 0.02)
  assert math.isclose(row["episode_secs"], 0.2)
  assert math.isclose(row["action_rate"], 3.0)
  assert row["survival_ci_low"] < 0.5 < row["survival_ci_high"]


def test_fallback_without_time_outs_key():
  # Without `time_outs`, anything done on the last step is treated as a timeout.
  res = benchmark.rollout(
      FakeEnv(with_time_outs=False), FakePolicy(), MAX_STEPS, 4, ["bench/err_body_pos"]
  )
  assert res.survived.tolist() == [False, True, True, True]


def test_no_survivors_gives_nan():
  class AllFail(FakeEnv):

    def step(self, actions):
      out = super().step(actions)
      done = np.ones(4, dtype=np.int64) if self.t == 2 else np.zeros(4, dtype=np.int64)
      return out[0], out[1], done, {"time_outs": np.zeros(4, dtype=bool), "log": {}}

  res = benchmark.rollout(AllFail(), FakePolicy(), MAX_STEPS, 4, ["bench/err_body_pos"])
  row = benchmark.summarize(res, 0.02, MAX_STEPS)
  assert row["survival_rate"] == 0.0
  assert math.isnan(row["action_rate"]) and math.isnan(row["bench/err_body_pos"])
  assert res.fail_step.tolist() == [2, 2, 2, 2]


def test_combine_results_weights_metrics_by_survivors():
  def mk(survived, metric):
    n = len(survived)
    return benchmark.RolloutResult(
        n,
        np.array(survived),
        np.where(survived, -1, 5),
        np.where(survived, 2.0, np.nan),
        {"bench/err_body_pos": metric},
    )

  a = mk([True, True], 0.1)  # 2 survivors, mean 0.1
  b = mk([True, False], 0.4)  # 1 survivor, mean 0.4
  c = mk([False], float("nan"))  # no survivor, metric ignored
  res = benchmark.combine_results([a, b, c])
  assert res.nworld == 5
  assert res.survived.tolist() == [True, True, True, False, False]
  assert math.isclose(res.metrics["bench/err_body_pos"], (0.2 + 0.4) / 3)
  row = benchmark.summarize(res, 0.02, 100)
  assert row["n_episodes"] == 5 and row["survival_rate"] == 0.6
  assert math.isclose(row["action_rate"], 2.0)


def test_single_world_repeats_pooling():
  # CPU/cpp path: 1 world per rollout, several repeats pooled together.
  class OneWorld(FakeEnv):

    def step(self, actions):
      out = super().step(actions)
      done = np.zeros(1, dtype=np.int64)
      to = np.zeros(1, dtype=bool)
      if self.t == MAX_STEPS - 1:
        done[0], to[0] = 1, True
      return out[0], np.zeros(1), done, {
          "time_outs": to,
          "log": {"Metrics/bench/err_body_pos": np.array(0.2)}
          if self.t == MAX_STEPS - 1 else {},
      }

  class Pol1:
    t = -1

    def __call__(self, obs):
      self.t += 1
      return np.full((1, 3), float(self.t))

  rs = [
      benchmark.rollout(OneWorld(), Pol1(), MAX_STEPS, 1, ["bench/err_body_pos"])
      for _ in range(3)
  ]
  res = benchmark.combine_results(rs)
  assert res.nworld == 3 and res.survived.all()
  assert math.isclose(res.metrics["bench/err_body_pos"], 0.2, rel_tol=1e-6)


def test_wilson_interval():
  lo, hi = benchmark.wilson_interval(8, 16)
  assert 0.25 < lo < 0.5 < hi < 0.75
  lo, hi = benchmark.wilson_interval(16, 16)
  assert hi == 1.0 and lo > 0.75
  assert all(math.isnan(v) for v in benchmark.wilson_interval(0, 0))


def test_parse_checkpoints():
  got = benchmark._parse_checkpoints(["a=/x/model_1.pt", "/y/model_2.pt"])  # pylint: disable=protected-access
  assert got == [("a", "/x/model_1.pt"), ("model_2.pt", "/y/model_2.pt")]


def test_csv_and_plots_run():
  rows = []
  for lab, k in (("baseline", 0.0), ("tuned", 0.1)):
    for s in (0.0, 1.0, 2.0):
      n_ok = max(0, 16 - int(s * 4 * (1 - k * 5)))
      lo, hi = benchmark.wilson_interval(n_ok, 16)
      rows.append({
          "label": lab, "push_scale": s, "survival_rate": n_ok / 16,
          "survival_ci_low": lo, "survival_ci_high": hi,
          "bench/err_body_pos": 0.05 + 0.01 * s, "bench/err_joint_pos": 0.8,
          "bench/err_anchor_pos": 0.1, "action_rate": 4.0 - k,
      })
  with tempfile.TemporaryDirectory() as d:
    benchmark._write_csv(os.path.join(d, "r.csv"), rows)  # pylint: disable=protected-access
    benchmark._plot(rows, d)  # pylint: disable=protected-access
    assert os.path.getsize(os.path.join(d, "r.csv")) > 0
    assert os.path.getsize(os.path.join(d, "survival_vs_push.png")) > 0
    assert os.path.getsize(os.path.join(d, "tracking_vs_push.png")) > 0


def test_replot_from_csv_roundtrip():
  rows = []
  for lab in ("baseline", "tuned"):
    for s in (0.0, 1.0, 3.0):
      lo, hi = benchmark.wilson_interval(10, 10)
      rows.append({
          "label": lab, "push_scale": s, "n_episodes": 10, "survival_rate": 1.0,
          "survival_ci_low": lo, "survival_ci_high": hi,
          "bench/err_body_pos": 0.05, "bench/err_joint_pos": 0.8,
          "bench/err_anchor_pos": 0.1, "action_rate": 0.25,
      })
  with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "results.csv")
    benchmark._write_csv(path, rows)  # pylint: disable=protected-access
    back = benchmark._read_csv(path)  # pylint: disable=protected-access
    assert back[0]["label"] == "baseline" and back[0]["push_scale"] == 0.0
    assert back[0]["n_episodes"] == 10.0
    benchmark._plot(back, d)  # pylint: disable=protected-access
    for stem in ("survival_vs_push", "tracking_vs_push"):
      for ext in ("png", "pdf"):
        assert os.path.getsize(os.path.join(d, f"{stem}.{ext}")) > 0


def test_paired_summary_uses_common_survivors_only():
  # Label "a" survives reps 0,1,2 ; label "b" falls on rep 2 (the hard seed).
  rows = []
  for rep, (ea, eb, sb) in enumerate([(1.0, 3.0, 1), (2.0, 4.0, 1), (9.0, 99.0, 0)]):
    rows.append({"label": "a", "push_scale": 2.0, "rep": rep, "survived": 1,
                 "action_rate": ea, "bench/err_body_pos": ea})
    rows.append({"label": "b", "push_scale": 2.0, "rep": rep, "survived": sb,
                 "action_rate": eb, "bench/err_body_pos": eb})
  out = benchmark.paired_summary(rows, ["a", "b"])
  by = {r["label"]: r for r in out}
  assert by["a"]["n_paired"] == 2 and by["a"]["n_total"] == 3
  # a is averaged over reps 0,1 only (not rep 2, which b did not survive).
  assert math.isclose(by["a"]["bench/err_body_pos"], 1.5)
  assert math.isclose(by["b"]["bench/err_body_pos"], 3.5)


def test_episode_rows_single_world_only():
  one = benchmark.RolloutResult(
      1, np.array([True]), np.array([-1]), np.array([0.5]), {"m": 0.1})
  many = benchmark.RolloutResult(
      2, np.array([True, False]), np.array([-1, 3]), np.array([0.5, 0.6]), {"m": 0.1})
  rows = benchmark.episode_rows("x", 1.0, [one, one], ["m"])
  assert len(rows) == 2 and rows[1]["rep"] == 1 and rows[0]["survived"] == 1
  assert benchmark.episode_rows("x", 1.0, [many], ["m"]) == []


def test_rollout_tap_records_per_step_arrays():
  # A tap whose `.last` is set by the env each step (as the metric hook does).
  class Tap:
    last = None

  tap = Tap()

  class TapEnv(FakeEnv):

    def step(self, actions):
      out = super().step(actions)
      tap.last = np.full(4, float(self.t))  # per-world error = step index
      return out

  res = benchmark.rollout(TapEnv(), FakePolicy(), MAX_STEPS, 4,
                          ["bench/err_body_pos"], tap=tap)
  assert res.step_err.shape == (MAX_STEPS, 4)
  # World 0 failed at step 3: that step and later are NaN; before = step index.
  assert np.allclose(res.step_err[:3, 0], [0, 1, 2])
  assert np.isnan(res.step_err[3:, 0]).all()
  # World 1 survives: every step recorded.
  assert np.allclose(res.step_err[:, 1], np.arange(MAX_STEPS))
  # Action rate: no diff on step 0, then 3.0 while alive.
  assert np.isnan(res.step_arate[0]).all() and res.step_arate[1, 1] == 3.0
  # Pooling keeps per-step arrays (worlds concatenated).
  pooled = benchmark.combine_results([res, res])
  assert pooled.step_err.shape == (MAX_STEPS, 8)
  # Without a tap nothing changes for old callers.
  plain = benchmark.rollout(FakeEnv(), FakePolicy(), MAX_STEPS, 4, ["bench/err_body_pos"])
  assert plain.step_err is None
