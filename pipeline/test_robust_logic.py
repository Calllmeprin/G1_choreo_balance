"""Unit tests for DR spec parsing, the run report, clip chaining and seams.

  python -m pytest pipeline/test_robust_logic.py -v

numpy/scipy/pyyaml only: no simulator, runs on any CPU machine.
"""

import csv
import json
import math
import os
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_REPO, "eval"))
sys.path.insert(0, os.path.join(_REPO, "tools", "routine"))
import chain_clips  # pylint: disable=g-import-not-at-top,wrong-import-position
import dr  # pylint: disable=g-import-not-at-top,wrong-import-position
import run_report  # pylint: disable=g-import-not-at-top,wrong-import-position
import seams  # pylint: disable=g-import-not-at-top,wrong-import-position

# ---------------------------------------------------------------------------
# dr.py: spec parsing must be strict and canonical.
# ---------------------------------------------------------------------------


def test_dr_default_is_off():
  assert dr.parse_spec("") == () and dr.parse_spec(None) == ()
  assert dr.parse_spec("none") == ()
  assert dr.label(()) == "none"


def test_dr_robust_is_all_components():
  assert dr.parse_spec("robust") == dr.ROBUST
  assert "cliptargets" not in dr.ROBUST       # changes the deploy contract
  assert dr.label(dr.parse_spec("robust")) == "robust"
  assert dr.label(dr.parse_spec("cliptargets,robust")) == "robust+cliptargets"


def test_dr_canonical_order_and_dedup():
  assert dr.parse_spec("gains, delay,gains") == ("delay", "gains")
  assert dr.label(dr.parse_spec("gains,delay")) == "delay+gains"


def test_dr_contract_components():
  comps = dr.parse_spec("robust,smooth,lpf")
  assert dr.contract_of(comps) == ("lpf",)
  assert dr.contract_of(dr.parse_spec("robust")) == ()
  d = dr.describe(dr.parse_spec("lpf,cliptargets,smooth"))
  assert d["policy_contract"] == ["lpf", "cliptargets"] and d["lpf_alpha"] == 0.5
  assert d["action_rate_weight_mult"] > 1


def test_dr_typo_raises():
  with pytest.raises(ValueError, match="Unknown DR"):
    dr.parse_spec("dealy")


def test_dr_describe_lists_ranges():
  d = dr.describe(dr.parse_spec("robust"))
  # Must cover the safety gate (tools/safety/default.yaml): latency 2 control
  # steps = 40 ms, gains x0.8/x1.2, friction x0.5 of the 0.6 foot friction.
  assert d["action_delay_s"][1] >= 0.04
  assert d["kp_scale"][0] <= 0.8 and d["kp_scale"][1] >= 1.2
  assert d["foot_friction"][0] < 0.3 and "torso_added_mass_kg" in d
  json.dumps(d)  # must be JSON-able (written to <run>/dr.json)
  assert "kp_scale" not in dr.describe(("delay",))


# ---------------------------------------------------------------------------
# seams.py
# ---------------------------------------------------------------------------


def test_seam_shift_maps_slice_and_speed():
  # slice from 10 s, slowed to 0.5x: source 12 s -> robot 4 s; 5 s dropped.
  assert seams.shift([5.0, 12.0, 30.0], 10.0, 0.5, end_s=25.0) == [4.0]


def test_seam_metrics_finds_bad_seam():
  dt, T, N = 0.02, 500, 4          # 10 s episode
  err = np.full((T, N), 0.05)
  ar = np.full((T, N), 1.0)
  t = (np.arange(T) + 1) * dt
  bad = np.abs(t - 6.0) <= 0.5      # seam at 6 s is rough
  err[bad] = 0.10
  ar[bad] = 3.0
  fail = np.array([-1, -1, int(6.1 / dt) - 1, 200])   # falls at 6.1 s (seam) and 4.0 s
  err[fail[2] + 1:, 2] = np.nan
  ar[fail[2] + 1:, 2] = np.nan
  summ, per = seams.seam_metrics(err, ar, fail, dt, [2.0, 6.0, 99.0], 0.5)
  assert summ["n_seams"] == 2               # 99 s is beyond the horizon
  assert summ["falls"] == 2 and summ["seam_falls"] == 1
  assert summ["worst_seam_s"] == 6.0
  assert 1.3 < summ["seam_err_ratio"] < 2.0
  assert summ["seam_arate_ratio"] > 1.5
  assert [p["falls"] for p in per] == [0, 1]


def test_seam_metrics_no_seams_is_nan_not_crash():
  summ, per = seams.seam_metrics(np.ones((10, 2)), np.ones((10, 2)),
                                 np.array([-1, -1]), 0.02, [], 0.5)
  assert summ["n_seams"] == 0 and per == []
  assert math.isnan(summ["seam_body_err"]) and math.isnan(summ["worst_seam_s"])


def test_seams_cli_roundtrip(tmp_path):
  src = tmp_path / "r.seams.json"
  src.write_text(json.dumps({"seams_s": [3.0, 9.0], "window_s": 0.4}))
  seams.main(["shift", str(src), str(tmp_path / "o.json"), "--start_s", "1"])
  got, w = seams.load(str(tmp_path / "o.json"))
  assert got == [2.0, 8.0] and w == 0.4


# ---------------------------------------------------------------------------
# chain_clips.py
# ---------------------------------------------------------------------------

CFG = chain_clips.robot_config.load("g1_29")


def _clip(path, seconds, x0=0.0, yaw=0.0, wave=0.5, fps=30):
  """Walk-in-place-ish clip: root drifts in x, arms swing, yawed by `yaw`."""
  n = int(seconds * fps)
  t = np.arange(n) / fps
  m = np.zeros((n, CFG.csv_num_cols))
  m[:, 0] = x0 + 0.1 * t
  m[:, 1] = 2.0
  m[:, 2] = 0.78
  m[:, 3:7] = Rotation.from_euler("z", (yaw + 0.05 * t)[:, None]).as_quat()
  m[:, 7:] = np.array(CFG.default_joint_pos) + wave * np.sin(2 * np.pi * 0.5 * t)[:, None]
  np.savetxt(path, m, delimiter=",")
  return m


def test_chain_starts_and_ends_in_stance_with_seams(tmp_path):
  _clip(tmp_path / "a.csv", 4.0)
  _clip(tmp_path / "b.csv", 3.0, x0=5.0, yaw=1.0, wave=-0.4)
  routine = {"fps": 30, "stance_hold_s": 1.0, "stance_blend_s": 1.5,
             "blend_s": 1.0,
             "clips": [{"csv": "a.csv"}, {"csv": "b.csv", "blend_s": 2.0}]}
  m, side = chain_clips.build(routine, str(tmp_path))

  stance = np.array(CFG.default_joint_pos)
  assert np.allclose(m[0, 7:], stance) and np.allclose(m[-1, 7:], stance)
  assert math.isclose(m[0, 2], 0.76) and math.isclose(m[-1, 2], 0.76)
  # 3 transitions: stance->a, a->b, b->stance.
  assert len(side["seams_s"]) == 3
  # hold 1 + blend 1.5 + a 4 + blend 2 + b 3 + blend 1.5 + hold 1 (+/- frames)
  assert abs(side["duration_s"] - 14.0) < 0.2
  assert math.isclose(side["seams_s"][0], 1.0 + 0.75, abs_tol=0.05)


def test_chain_is_continuous_and_reanchored(tmp_path):
  _clip(tmp_path / "a.csv", 4.0)
  _clip(tmp_path / "b.csv", 3.0, x0=5.0, yaw=1.0, wave=-0.4)
  routine = {"clips": [{"csv": "a.csv"}, {"csv": "b.csv"}]}
  m, side = chain_clips.build(routine, str(tmp_path))
  # No teleport: root moves < 1 cm/frame, joints < 0.1 rad/frame everywhere.
  assert np.abs(np.diff(m[:, 0:3], axis=0)).max() < 0.01
  assert np.abs(np.diff(m[:, 7:], axis=0)).max() < 0.1
  # Orientation is continuous (no quaternion flip jumps of large angle).
  r = Rotation.from_quat(m[:, 3:7])
  step = (r[1:] * r[:-1].inv()).magnitude()
  assert step.max() < 0.05
  # Clip b starts where a ended (x ~ 0.4 m, not at its own x0 = 5 m).
  b0 = int(round(side["segments"][1]["start_s"] * 30))
  assert abs(m[b0, 0] - 0.4) < 0.02


def test_chain_speed_resamples(tmp_path):
  _clip(tmp_path / "a.csv", 4.0)
  m, side = chain_clips.build(
      {"stance_hold_s": 0, "stance_blend_s": 0,
       "clips": [{"csv": "a.csv", "speed": 0.5}]}, str(tmp_path))
  seg = side["segments"][0]
  assert abs((seg["end_s"] - seg["start_s"]) - 8.0) < 0.1   # 4 s at half speed


def test_chain_rejects_wrong_width(tmp_path):
  np.savetxt(tmp_path / "bad.csv", np.zeros((10, 30)), delimiter=",")
  with pytest.raises(ValueError, match="columns"):
    chain_clips.build({"clips": [{"csv": "bad.csv"}]}, str(tmp_path))


def test_min_jerk_is_smooth():
  w = chain_clips.min_jerk(30)
  assert 0 < w[0] < 0.01 and 0.99 < w[-1] < 1 and np.all(np.diff(w) > 0)


# ---------------------------------------------------------------------------
# run_report.py
# ---------------------------------------------------------------------------


def _write_results(path, rows):
  os.makedirs(os.path.dirname(path), exist_ok=True)
  keys = sorted({k for r in rows for k in r})
  with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)


def _row(scale, surv, **kw):
  r = {"label": "quick", "push_scale": scale, "survival_rate": surv,
       "survival_ci_low": surv - 0.05, "survival_ci_high": min(1, surv + 0.05),
       "n_episodes": 64, "bench/err_body_pos": 0.04, "bench/err_anchor_pos": 0.1,
       "bench/err_anchor_rot": 0.05, "bench/err_joint_pos": 0.2,
       "action_rate": 0.8, "mean_fail_time_s": "nan", "dr": "none"}
  r.update(kw)
  return r


def test_report_end_to_end(tmp_path):
  runs = tmp_path / "runs"
  run = runs / "dance_1211_0700"
  _write_results(str(run / "eval" / "results.csv"), [
      _row(0.0, 1.0, n_seams=2, seam_falls=0, falls=0, seam_body_err=0.04,
           base_body_err=0.04, seam_err_ratio=1.0, seam_arate=0.8,
           base_arate=0.8, seam_arate_ratio=1.0, worst_seam_s=6.0),
      _row(1.0, 0.9, n_seams=2, seam_falls=2, falls=6, seam_body_err=0.08,
           base_body_err=0.04, seam_err_ratio=2.0, seam_arate=0.8,
           base_arate=0.8, seam_arate_ratio=1.0, worst_seam_s=6.0),
      _row(2.0, 0.5)])
  _write_results(str(run / "eval_dr" / "results.csv"),
                 [_row(0.0, 1.0, dr="robust"), _row(1.0, 0.8, dr="robust")])
  # An OLD timing log must be upgraded in place, its rows kept.
  tlog = runs / "timing_log.csv"
  tlog.write_text(run_report.OLD_HEADER + "\n" + "x," * 18 + "x\n")

  run_report.main(["--run", str(run), "--meta", "clip=dance", "iters=500",
                   "dr=robust", "ep_secs=20.0", "when=2026-12-11_07:00"])

  md = (run / "report.md").read_text()
  assert "survival at training pushes 0.90" in md
  assert "fall(s) start at a seam" in md and "2.00x the rest" in md
  assert "under domain randomization survival 1x = 0.80" in md
  assert "## Seams (continuity)" in md

  lines = tlog.read_text().splitlines()
  assert lines[0] == run_report.HEADER
  assert lines[1].startswith("x,x")              # old row untouched
  rows = list(csv.DictReader(open(tlog)))
  assert rows[1]["surv_1x"] == "0.900" and rows[1]["dr"] == "robust"
  assert rows[1]["seam_falls_1x"] == "2" and rows[1]["dr_surv_1x"] == "0.800"
  assert rows[1]["run"] == "dance_1211_0700"
  assert len(lines[2].split(",")) == len(run_report.HEADER.split(","))
  assert "dance_1211_0700" in (runs / "report_log.md").read_text()


def test_report_clean_run_has_no_flags(tmp_path):
  run = tmp_path / "runs" / "ok"
  _write_results(str(run / "eval" / "results.csv"),
                 [_row(0.0, 1.0), _row(1.0, 1.0), _row(2.0, 0.97)])
  md, extra = run_report.build_report(str(run), {"dr": "none"})
  assert "no red flags" in md and "Seams" not in md
  assert extra["seam_falls_1x"] == "" and extra["action_rate_1x"] == "0.8000"


def test_report_without_eval_does_not_crash(tmp_path):
  run = tmp_path / "runs" / "broken"
  os.makedirs(run)
  run_report.main(["--run", str(run), "--meta", "clip=x"])
  assert "eval failed?" in (run / "report.md").read_text()
