"""Unit tests for the pure helpers of tools/preflight.py (stdlib + pytest, Windows ok)."""

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preflight as pf  # pylint: disable=wrong-import-position


def test_parse_pins_ignores_comments_and_unpinned():
  text = "# header\nnumpy==2.5.5\nmujoco==4.1.0   # safety\nfoo>=1\n-e git+x\nWarp_Lang==1.19.0\ntorch[cuda]==2.15.0\n"
  assert pf.parse_pins(text) == {"numpy": "2.5.5", "mujoco": "4.1.0", "warp-lang": "1.19.0", "torch": "2.15.0"}


def test_diff_pins():
  missing, wrong = pf.diff_pins({"a": "1", "b": "2", "c": "3"}, {"a": "1", "b": "2.1"})
  assert missing == ["c"] and wrong == [("b", "2", "2.1")]


def test_driver_major():
  assert pf.driver_major("580.196.11") == 580 and pf.driver_major("n/a") == -1


def test_real_lock_files_parse():
  # Every lock we compare against must yield pins (catches a renamed/moved lock).
  for rel in ["env_lock/playground_requirements.txt", "cloud/requirements/lock-cu12.txt",
              "cloud/requirements/lock-cu13.txt", "tools/requirements-tools.txt"]:
    pins = pf.parse_pins((pf.REPO / rel).read_text())
    assert len(pins) >= 5, rel


def test_quick_run_exits_cleanly(tmp_path):
  # Whole script on whatever machine runs the tests: must not crash; 0 or 1 only.
  out = tmp_path / "pf.json"
  p = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "preflight.py"),
                      "--quick", "--json", str(out)], capture_output=True, text=True, timeout=300)
  assert p.returncode in (0, 1), p.stderr[-2000:]
  assert "PREFLIGHT" in p.stdout and out.exists()
