"""Auto-resume tests: pipeline/resume.py + the new_clip.sh retry loop + resume_run.sh.

  $PY -m pytest pipeline/test_auto_resume.py -v      (PY = a python with torch)

No GPU, no MuJoCo training: new_clip.sh is driven with a FAKE "python" that
imitates rsl_rl's checkpoint behaviour (model_<it>.pt every save_interval,
final model_<last>.pt, resume continues at the stored iter) and can crash
once at a chosen iteration. prep_motion runs for real (numpy). Eval, render,
export are stubbed out. Linux only (bash + flock); skipped elsewhere.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest

torch = pytest.importorskip("torch")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import resume  # pylint: disable=g-import-not-at-top,wrong-import-position

needs_bash = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("flock") is None,
    reason="needs bash + flock (Linux)")


def save_ckpt(path, it):
  torch.save({"actor_state_dict": {"w": torch.zeros(1)}, "critic_state_dict": {},
              "optimizer_state_dict": {}, "iter": it, "infos": None}, path)


# --- resume.py ---------------------------------------------------------------


def test_plan_scratch_and_counts(tmp_path):
  run = tmp_path / "run"; (run / "train").mkdir(parents=True)
  assert resume.plan(str(run), 0, 300) == (None, 300)          # nothing saved yet
  save_ckpt(run / "train" / "model_100.pt", 100)
  save_ckpt(run / "train" / "model_200.pt", 200)
  # last = 299; from 200 we redo 200 and need 200..299 -> 100 iterations
  assert resume.plan(str(run), 0, 300) == (str(run / "train" / "model_200.pt"), 100)
  save_ckpt(run / "train" / "model_299.pt", 299)
  assert resume.plan(str(run), 0, 300)[1] == 0                  # finished


def test_plan_warm_start_counts(tmp_path):
  # warm from model_2999 with 500 iters -> last 3498 (matches real runs)
  run = tmp_path / "run"; (run / "train").mkdir(parents=True)
  save_ckpt(run / "train" / "model_3200.pt", 3200)
  assert resume.plan(str(run), 2999, 500)[1] == 3498 + 1 - 3200


def test_truncated_newest_is_skipped_and_quarantined(tmp_path):
  d = tmp_path / "train"; d.mkdir()
  save_ckpt(d / "model_100.pt", 100)
  save_ckpt(d / "model_200.pt", 200)
  data = (d / "model_200.pt").read_bytes()
  (d / "model_200.pt").write_bytes(data[: len(data) // 3])     # power cut mid-save
  assert resume.latest_loadable(str(d)) == (str(d / "model_100.pt"), 100)
  assert (d / "model_200.pt.broken").exists() and not (d / "model_200.pt").exists()


# --- new_clip.sh with a fake trainer ------------------------------------------

FAKE_PY = r'''#!/usr/bin/env bash
# Fake interpreter: training/eval/render/export are imitated, the rest runs for real.
REAL="__REAL__"
case "$*" in
  *mujoco_playground.rl.rsl_rl.train*|*train_hooks.py*)
    echo "FAKE_TRAIN RESUME_FULL=${RESUME_FULL:-} PUSH_MULT=${PUSH_MULT:-} $*" >> "$FAKE_LOG"
    exec "$REAL" - "$@" <<'PYEOF'
import json, os, sys, torch
a = dict(x.split("=", 1) for x in sys.argv[1:] if x.startswith("--") and "=" in x)
ov = json.loads(a["--overrides"]); n, every = ov["max_iterations"], ov["save_interval"]
logdir = a["--logdir"]; os.makedirs(logdir, exist_ok=True)
start = 0
if "--resume_path" in a and os.path.exists(a["--resume_path"]):
    start = torch.load(a["--resume_path"], weights_only=False)["iter"]
crash = int(os.environ.get("FAKE_CRASH_AT", "-1")); flag = os.path.join(logdir, ".crashed")
def save(it):
    torch.save({"actor_state_dict": {}, "critic_state_dict": {}, "optimizer_state_dict": {},
                "iter": it, "infos": None}, os.path.join(logdir, f"model_{it}.pt"))
for it in range(start, start + n):
    if it == crash and not os.path.exists(flag):
        open(flag, "w").close(); print("FAKE crash at", it); sys.exit(1)
    if it % every == 0: save(it)
save(start + n - 1)
PYEOF
    ;;
  *benchmark.py*|*render_rollout.py*|*export_policy.py*) exit 0 ;;
esac
exec "$REAL" "$@"
'''


def make_env(tmp_path, **extra):
  fake = tmp_path / "fakepy"
  fake.write_text(FAKE_PY.replace("__REAL__", sys.executable)); fake.chmod(0o755)
  clip = tmp_path / "clip.csv"
  m = np.zeros((90, 36)); m[:, 2] = 0.78; m[:, 6] = 1.0       # 3 s standing
  np.savetxt(clip, m, delimiter=",")
  env = {k: v for k, v in os.environ.items()
         if k not in ("KIT_SPEC", "OBS_SPEC", "DR", "PUSH_MULT", "AUTO_RESUME", "RESUME_RUN")}
  env.update(PY=str(fake), MJP_DIR=str(tmp_path), MONITOR="0", DEVICE="cpu",
             SAVE_EVERY="10", FAKE_LOG=str(tmp_path / "fake.log"), ROBOT="g1_29",
             AUTO_RESUME_WAIT="0")
  env.update(extra)
  return env, clip


@pytest.fixture
def repo(tmp_path):
  """A throw-away copy of the repo: runs/ and timing logs of the real one stay clean."""
  dst = tmp_path / "repo"
  shutil.copytree(REPO, dst, ignore=shutil.ignore_patterns(
      "runs", ".git", ".venv*", "__pycache__", "*.onnx", "*.pt"))
  return str(dst)


def the_run(repo):
  runs = [d for d in os.listdir(os.path.join(repo, "runs")) if d.startswith("clip_")]
  assert len(runs) == 1, runs
  return os.path.join(repo, "runs", runs[0])


@needs_bash
def test_auto_resume_after_crash(tmp_path, repo):
  env, clip = make_env(tmp_path, AUTO_RESUME="1", FAKE_CRASH_AT="25")
  p = subprocess.run(["bash", os.path.join(repo, "pipeline", "new_clip.sh"), str(clip), "50"],
                     env=env, capture_output=True, text=True, cwd=repo, timeout=300)
  assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
  run = the_run(repo)
  log = (tmp_path / "fake.log").read_text().splitlines()
  assert len(log) == 2                                  # crash + one resume
  assert "RESUME_FULL=0" in log[0] and "RESUME_FULL=1" in log[1]
  assert "model_20.pt" in log[1] and '"max_iterations": 30' in log[1]  # 20..49
  assert os.path.exists(os.path.join(run, "train", "model_49.pt"))
  assert open(os.path.join(run, "run_state")).read().strip() == "done"


@needs_bash
def test_default_off_crash_is_fatal(tmp_path, repo):
  env, clip = make_env(tmp_path, FAKE_CRASH_AT="25")
  p = subprocess.run(["bash", os.path.join(repo, "pipeline", "new_clip.sh"), str(clip), "50"],
                     env=env, capture_output=True, text=True, cwd=repo, timeout=300)
  assert p.returncode == 1
  assert len((tmp_path / "fake.log").read_text().splitlines()) == 1


@needs_bash
def test_resume_run_after_reboot(tmp_path, repo):
  # First start dies (AUTO_RESUME off = like a reboot killing everything) ...
  env, clip = make_env(tmp_path, FAKE_CRASH_AT="35", PUSH_MULT="1.5")
  p = subprocess.run(["bash", os.path.join(repo, "pipeline", "new_clip.sh"), str(clip), "50"],
                     env=env, capture_output=True, text=True, cwd=repo, timeout=300)
  assert p.returncode == 1
  run = the_run(repo)
  assert open(os.path.join(run, "run_state")).read().strip() == "training"
  # ... the finder lists it ...
  q = subprocess.run(["bash", os.path.join(repo, "tools", "resume_unfinished.sh")],
                     env=env, capture_output=True, text=True, cwd=repo)
  assert "UNFINISHED (training)" in q.stdout and run in q.stdout
  # ... and resume_run.sh replays run.env, even from a polluted terminal.
  env2 = dict(env, KIT_SPEC="/nonexistent.yaml", PUSH_MULT="9")
  r = subprocess.run(["bash", os.path.join(repo, "pipeline", "resume_run.sh"), run],
                     env=env2, capture_output=True, text=True, cwd="/", timeout=300)
  assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
  log = (tmp_path / "fake.log").read_text().splitlines()
  assert "RESUME_FULL=1 PUSH_MULT=1.5" in log[-1] and "model_30.pt" in log[-1]
  assert os.path.exists(os.path.join(run, "train", "model_49.pt"))
  assert open(os.path.join(run, "run_state")).read().strip() == "done"
  assert "prep skipped" in open(os.path.join(run, "pipeline.log")).read()


def test_resume_full_patch_on_real_rsl_rl(monkeypatch, tmp_path):
  """train_hooks' RESUME_FULL patch must flip critic=True on the REAL rsl_rl class
  (train.py passes critic=False). Uses a stub runner, no env/GPU."""
  runners = pytest.importorskip("rsl_rl.runners")
  seen = {}

  class Alg:
    def load(self, d, cfg, strict):
      seen.update(cfg); return True

  orig = runners.OnPolicyRunner.load
  monkeypatch.setenv("RESUME_FULL", "1")
  # Same patch body as train_hooks.main() step 3 (kept in sync by this test).
  import importlib, train_hooks  # pylint: disable=g-import-not-at-top,import-outside-toplevel,multiple-imports
  monkeypatch.setattr(train_hooks.runpy, "run_module", lambda *a, **k: None)
  monkeypatch.setattr(train_hooks.dr, "install_build_hook", lambda c: None)
  try:
    train_hooks.main()
    stub = type("R", (), {"alg": Alg()})()
    p = str(tmp_path / "rf_test.pt")
    save_ckpt(p, 7)
    runners.OnPolicyRunner.load(stub, p, {"actor": True, "critic": False,
                                          "optimizer": True, "iteration": True})
    assert seen["critic"] is True and stub.current_learning_iteration == 7
  finally:
    runners.OnPolicyRunner.load = orig


@needs_bash
@pytest.mark.parametrize("bf16", ["1", None])
def test_bf16_flag_reaches_trainer_only_when_set(tmp_path, repo, bf16):
  extra = {"BF16": bf16} if bf16 else {}
  env, clip = make_env(tmp_path, **extra)
  if not bf16:
    env.pop("BF16", None)                              # caller's shell must not leak in
  p = subprocess.run(["bash", os.path.join(repo, "pipeline", "new_clip.sh"), str(clip), "4"],
                     env=env, capture_output=True, text=True, cwd=repo, timeout=300)
  assert p.returncode == 0, p.stdout[-2000:]
  line = (tmp_path / "fake.log").read_text()
  assert ("--use_bfloat16" in line) == bool(bf16)
  assert ('"nworld": 4096' in line)                  # default NWORLD unchanged


@needs_bash
@pytest.mark.parametrize("force", [None, "1"])
def test_bf16_with_warm_start_is_refused(tmp_path, repo, force):
  # bf16 fine-tune from a trained checkpoint diverged (value loss 2.5e9, NaN)
  # in the 11 Dec GPU A/B: the pipeline must refuse it unless forced.
  import torch
  ck = tmp_path / "init.pt"
  torch.save({"actor_state_dict": {}, "iter": 10}, ck)
  extra = {"BF16": "1"}
  if force:
    extra["BF16_FORCE"] = force
  env, clip = make_env(tmp_path, **extra)
  if not force:
    env.pop("BF16_FORCE", None)
  p = subprocess.run(["bash", os.path.join(repo, "pipeline", "new_clip.sh"), str(clip), "4", str(ck)],
                     env=env, capture_output=True, text=True, cwd=repo, timeout=300)
  if force:
    assert "diverges" not in p.stdout
  else:
    assert p.returncode == 1 and "diverges" in p.stdout
    assert not (tmp_path / "fake.log").exists()        # trainer never started
