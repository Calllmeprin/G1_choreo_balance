"""Tests for tools/pre_submit.py (no simulator needed except where noted).

  .venv-tools/bin/python -m pytest tools/test_pre_submit.py -v

Source checks run on throwaway git repos in tmp_path. The ONNX step uses the
sim2sim bundle if SAFETY_TEST_BUNDLE points at g1_23_mjcf (else skipped).
"""

import datetime as dt
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import pre_submit  # pylint: disable=g-import-not-at-top,wrong-import-position

BUNDLE = os.environ.get("SAFETY_TEST_BUNDLE",
                        os.path.join(HERE, "..", "runs", "mjcf", "g1_23_mjcf"))


def _git(repo, *args):
  subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                 check=True, capture_output=True)


def _repo(tmp_path, files):
  repo = tmp_path / "repo"
  repo.mkdir()
  _git(repo, "init", "-q", "-b", "main")
  for name, text in files.items():
    p = repo / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
  _git(repo, "add", "-A")
  _git(repo, "commit", "-q", "-m", "init")
  return repo


class _Args:
  def __init__(self, repo, out):
    self.repo, self.out_dir = str(repo), str(out)


def _by_name(items, fragment):
  return next(i for i in items if fragment in i.name)


def test_clean_repo_passes_and_builds_archive(tmp_path):
  repo = _repo(tmp_path, {"README.md": "hi", "requirements.txt": "numpy", "a.py": "x = 1\n"})
  items = pre_submit.step_source(_Args(repo, tmp_path / "out"))
  assert _by_name(items, "no uncommitted").status == "PASS"
  assert _by_name(items, "no credentials").status == "PASS"
  assert _by_name(items, "archive").status == "PASS"
  assert any(f.startswith("source_") for f in os.listdir(tmp_path / "out"))
  assert _by_name(items, "HEAD is pushed").status == "WARN"      # no remote here


def test_uncommitted_change_fails_untracked_warns(tmp_path):
  repo = _repo(tmp_path, {"README.md": "hi", "a.py": "x = 1\n"})
  (repo / "a.py").write_text("x = 2\n")
  (repo / "new.py").write_text("y = 1\n")
  items = pre_submit.step_source(_Args(repo, tmp_path / "out"))
  assert _by_name(items, "no uncommitted").status == "FAIL"
  assert _by_name(items, "untracked").status == "WARN"


def test_secret_is_found_but_never_printed(tmp_path):
  fake = "AKIA" + "A" * 16           # built at runtime so this file holds no key
  repo = _repo(tmp_path, {"README.md": "hi", "conf.py": f'KEY = "{fake}"\n'})
  items = pre_submit.step_source(_Args(repo, tmp_path / "out"))
  hit = _by_name(items, "credentials")
  assert hit.status == "FAIL" and "conf.py:1" in hit.detail and fake not in hit.detail


def test_motion_and_weight_files_warn_in_public_repo(tmp_path):
  repo = _repo(tmp_path, {"README.md": "hi", "motions/dance1_lafan.bin": "x", "w/policy.onnx": "x"})
  items = pre_submit.step_source(_Args(repo, tmp_path / "out"))
  w = _by_name(items, "PUBLIC repo")
  assert w.status == "WARN" and "policy.onnx" in w.detail and "lafan" in w.detail


def test_pushed_check_against_a_real_remote(tmp_path):
  repo = _repo(tmp_path, {"README.md": "hi"})
  bare = tmp_path / "bare.git"
  subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
  _git(repo, "remote", "add", "origin", str(bare))
  _git(repo, "push", "-q", "origin", "main")
  assert pre_submit._pushed_item(str(repo), "main").status == "PASS"    # pylint: disable=protected-access
  (repo / "b.py").write_text("1\n")
  _git(repo, "add", "-A")
  _git(repo, "commit", "-q", "-m", "second")
  item = pre_submit._pushed_item(str(repo), "main")                     # pylint: disable=protected-access
  assert item.status == "FAIL" and "push" in item.detail


def test_deadline_countdown():
  tz = pre_submit.TZ
  dl = dt.datetime(2026, 12, 16, 12, 0, tzinfo=tz)
  assert pre_submit.step_deadline(1, None, now=dl - dt.timedelta(days=2))[0].status == "PASS"
  assert pre_submit.step_deadline(1, None, now=dl - dt.timedelta(hours=1))[0].status == "WARN"
  assert pre_submit.step_deadline(1, None, now=dl + dt.timedelta(minutes=1))[0].status == "FAIL"


def _row(ms, survives):
  steps = ms / 20.0
  return {"name": f"lat{ms}", "required": False, "scenario": {"latency_steps": [steps, steps]},
          "results": [{"name": "survival_rate", "value": 1.0 if survives else 0.0}]}


def test_latency_margin_is_last_delay_before_first_failure():
  rows = [_row(20, True), _row(30, True), _row(35, True), _row(40, False), _row(50, False)]
  rows.append({"name": "rand", "scenario": {"latency_steps": [1, 2]}, "results": []})
  assert pre_submit.latency_margin_ms(rows) == (35.0, 40.0)
  assert pre_submit.latency_margin_ms([_row(20, True), _row(40, True)]) == (40.0, None)
  assert pre_submit.latency_margin_ms([]) == (None, None)


def test_end_to_end_without_simulation(tmp_path):
  pytest.importorskip("onnxruntime")
  onnx_path = os.path.join(BUNDLE, "policy.onnx")
  if not os.path.exists(onnx_path):
    pytest.skip(f"no sim2sim bundle at {BUNDLE}")
  out = tmp_path / "out"
  rc = pre_submit.main(["--robot", "g1_23", "--onnx", onnx_path, "--skip_sim",
                        "--out_dir", str(out), "--deadline", "2099-01-01T00:00"])
  j = json.load(open(out / "pre_submit.json", encoding="utf-8"))
  onnx_items = [i for i in j["items"] if i["step"] == "onnx"]
  assert onnx_items and all(i["status"] == "PASS" for i in onnx_items)
  assert any(i["step"] == "people" for i in j["items"])
  assert rc in (0, 1)    # source steps depend on the state of this checkout


def test_wrong_robot_fails_onnx_step(tmp_path):
  pytest.importorskip("onnxruntime")
  onnx_path = os.path.join(BUNDLE, "policy.onnx")
  if not os.path.exists(onnx_path):
    pytest.skip(f"no sim2sim bundle at {BUNDLE}")
  class A:
    onnx, spec, robot = onnx_path, None, "r1"      # g1_23 policy on the R1 profile
  items = pre_submit.step_onnx(A)
  assert any(i.status == "FAIL" for i in items)
