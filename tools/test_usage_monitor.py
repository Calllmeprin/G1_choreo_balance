"""Unit tests for usage_monitor.py (no GPU needed): python3 -m pytest tools/test_usage_monitor.py"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import usage_monitor as um  # noqa: E402


def test_cpu_usage_total_and_busiest_core():
    prev = {"cpu": (0, 0), "cpu0": (0, 0), "cpu1": (0, 0)}
    cur = {"cpu": (110, 200), "cpu0": (100, 100), "cpu1": (10, 100)}
    total, core = um.cpu_usage(prev, cur)
    assert total == 55.0 and core == 100.0  # one pegged core = Python loop bound


def test_summary_throttle_and_shared(tmp_path):
    p = tmp_path / "u.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=um.COLUMNS)
        w.writeheader()
        for i, (cap, procs) in enumerate([(1, 1), (1, 2), (0, 1), (0, 1)]):
            w.writerow({"time": f"00:00:0{i}", "gpu_util": 90, "power_w": 95,
                        "pwr_cap": cap, "therm": 0, "n_gpu_procs": procs})
    s = um.summarize(p)
    assert s["samples"] == 4
    assert s["pct_time_pwr_cap"] == 50.0
    assert s["pct_time_shared_gpu"] == 25.0
    assert s["gpu_util"]["mean"] == 90.0


def test_summary_empty_log(tmp_path):
    p = tmp_path / "u.csv"
    p.write_text(",".join(um.COLUMNS) + "\n")
    assert um.summarize(p)["samples"] == 0
