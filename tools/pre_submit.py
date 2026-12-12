"""Pre-submission gate: run this before EVERY upload to the organizers.

One command that answers "is it safe to press submit?". It chains the checks we
already have and adds the ones that bite on deadline day:

  1. Time left until the round's deadline (round 1: 16 Dec 12:00, final: 18 Dec
     09:00, Asia/Bangkok; change with --deadline).
  2. The ONNX file: loads, ONE self-contained file, shapes match the robot
     profile, finite + deterministic, CPU latency (tools/validate_onnx.py).
  3. The starter-kit interface, if --spec is given (tools/check_interface.py).
  4. Safety gate in simulation (tools/safety_check.py): required scenarios
     incl. the stage show, and the latency margin (how many ms of delay it
     survives; we want >= 40 ms).
  5. The reference motion (tools/safety/check_motion.py): self-collision.
  6. The source package: git clean and pushed, no secrets, no big or
     LAFAN-derived data files tracked (the repo is public), README and
     requirements present, and a `git archive` zip that builds.
  7. A printed list of things only people can check (portal login, file name,
     a second person running the zip on a clean machine, off-machine backup).

Exit code 0 = no FAIL (WARN and MANUAL are for you to read), 1 = FAIL,
2 = bad input. Nothing is uploaded, tagged or pushed.

Example (Linux; Windows: .venv-tools\\Scripts\\python)
  .venv-tools/bin/python tools/pre_submit.py --round 1 --robot g1_23 \\
      --onnx submit/policy.onnx --motion runs/x/ref.npz \\
      --train_xml runs/mjcf/g1_23_mjcf/g1_23_scene.xml \\
      --unitree_mujoco ~/src/unitree_assets/unitree_mujoco --workers 4 \\
      --out_dir submit/pre_submit
  ... --skip_sim          # everything except the simulation (fast, ~5 s)

Needs: numpy, pyyaml, onnxruntime (+ mujoco for the simulation steps).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
TZ = dt.timezone(dt.timedelta(hours=7))   # Asia/Bangkok, where the event is
DEADLINES = {1: dt.datetime(2026, 12, 16, 12, 0, tzinfo=TZ),
             2: dt.datetime(2026, 12, 18, 9, 0, tzinfo=TZ)}

# What a leaked credential looks like. Matches are reported by file:line only,
# never printed.
SECRET_PATTERNS = [
    ("AWS access key id", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("GitHub token", re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}")),
    ("Anthropic/OpenAI style key", re.compile(r"sk-(?:ant-)?[A-Za-z0-9_-]{32,}")),
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("AWS secret", re.compile(r"aws_secret_access_key\s*[=:]\s*\S{20,}", re.I)),
]
# Tracked files that should not sit in a PUBLIC repo (LAFAN1 is CC BY-NC-ND:
# motions and policies trained on it are for team use only).
DATA_SUFFIXES = (".npz", ".pt", ".pth", ".onnx", ".bvh", ".fbx", ".ckpt", ".safetensors")
MAX_TRACKED_MB = 25.0
MAX_ARCHIVE_MB = 100.0   # organizers' limit unknown: ask on 15 Dec

MANUAL = [
    "File name and upload format are exactly what the organizers asked for (ONNX name, zip or repo link).",
    "Someone has logged in to the submission portal BEFORE the deadline and knows who presses Submit.",
    "A second person unpacks the source zip and runs the ONNX on a clean machine (Docker fallback) and gets the same result.",
    "Off-machine backup done: `bash tools/backup_offmachine.sh` (laptop-only checkpoints and unpushed branches).",
    "The ONNX you upload is the one that was checked: compare the SHA-256 printed above with the file on the portal.",
    "After submitting: save the confirmation and tag the commit, e.g. `git tag submit-round1-<hash>`.",
]


@dataclasses.dataclass
class Item:
  status: str          # PASS / FAIL / WARN / SKIP / MANUAL
  step: str
  name: str
  detail: str = ""


# ============================================================================
# Helpers.
# ============================================================================
def _run(cmd: list, cwd: str = REPO, timeout: float | None = None):
  p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                     check=False)
  return p.returncode, (p.stdout or "") + (p.stderr or "")


def _git(args: list, repo: str):
  return _run(["git", "-C", repo, *args])


def sha256(path: str) -> str:
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def _tail(text: str, n: int = 3) -> str:
  lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
  return " | ".join(lines[-n:])


# ============================================================================
# Steps. Each returns a list of Item.
# ============================================================================
def step_deadline(round_no: int, deadline: dt.datetime | None,
                  now: dt.datetime | None = None) -> list:
  dl = deadline or DEADLINES[round_no]
  left = dl - (now or dt.datetime.now(TZ))
  hours = left.total_seconds() / 3600
  label = f"round {round_no} deadline {dl:%a %d %b %H:%M} (Bangkok)"
  if hours < 0:
    return [Item("FAIL", "time", label, f"passed {-hours:.1f} h ago")]
  txt = f"{int(hours // 24)} d {int(hours % 24)} h left" if hours >= 24 else f"{hours:.1f} h left"
  if hours < 3:
    return [Item("WARN", "time", label, f"{txt}: no new training, only submit what is already checked")]
  return [Item("PASS", "time", label, txt)]


def step_onnx(args) -> list:
  if not os.path.exists(args.onnx):
    return [Item("FAIL", "onnx", "file exists", args.onnx)]
  size = os.path.getsize(args.onnx) / 1e6
  out = [Item("PASS", "onnx", "file", f"{args.onnx} {size:.2f} MB, sha256 {sha256(args.onnx)}")]
  side = [f for f in os.listdir(os.path.dirname(os.path.abspath(args.onnx)))
          if f.startswith(os.path.basename(args.onnx)) and f != os.path.basename(args.onnx)]
  if side:
    out.append(Item("FAIL", "onnx", "single file", f"side files next to it: {side}"))
  cmd = [sys.executable, os.path.join(HERE, "validate_onnx.py"), "--onnx", args.onnx]
  cmd += ["--spec", args.spec] if args.spec else ["--robot", args.robot]
  rc, text = _run(cmd)
  out.append(Item("PASS" if rc == 0 else "FAIL", "onnx", "validate_onnx.py (load, single file, shapes, finite, CPU latency)",
                  _tail(text, 2)))
  return out


def step_interface(args) -> list:
  if not args.spec:
    return [Item("MANUAL", "interface", "starter-kit interface",
                 "not checked: on 15 Dec fill robots/starter_kit_template.yaml and rerun with --spec")]
  cmd = [sys.executable, os.path.join(HERE, "check_interface.py"), "--spec", args.spec,
         "--robot", args.robot]
  rc, text = _run(cmd)
  return [Item("PASS" if rc == 0 else "FAIL", "interface", "check_interface.py vs starter kit",
               _tail(text, 3))]


def latency_margin_ms(scenarios: list) -> tuple:
  """(largest delay in ms the policy survives in all seeds, first failing delay).

  Reads the safety report's scenarios named latency_* with a fixed latency.
  """
  pts = []
  for row in scenarios:
    sc = row.get("scenario") or {}
    lat = sc.get("latency_steps")
    if not lat or lat[0] != lat[1] or row.get("error") or not row.get("results"):
      continue
    surv = next((r["value"] for r in row["results"] if r["name"] == "survival_rate"), None)
    if surv is None:
      continue
    pts.append((float(lat[0]) * 20.0, surv >= 1.0))
  pts.sort()
  ok = [ms for ms, good in pts if good]
  bad = [ms for ms, good in pts if not good]
  if not pts:
    return None, None
  # margin = last delay before the first failure
  first_bad = min(bad) if bad else None
  passing = [ms for ms in ok if first_bad is None or ms < first_bad]
  return (max(passing) if passing else 0.0), first_bad


def step_safety(args) -> list:
  if args.skip_sim:
    return [Item("SKIP", "safety", "simulation safety gate", "--skip_sim")]
  need = [args.motion, args.train_xml]
  if not all(need):
    return [Item("FAIL", "safety", "inputs", "--motion and --train_xml are needed (or --skip_sim)")]
  out_dir = os.path.join(args.out_dir, "safety")
  cmd = [sys.executable, os.path.join(HERE, "safety_check.py"), "--robot", args.robot,
         "--onnx", args.onnx, "--motion", args.motion, "--train_xml", args.train_xml,
         "--workers", str(args.workers), "--out_dir", out_dir]
  if args.unitree_mujoco:
    cmd += ["--unitree_mujoco", os.path.expanduser(args.unitree_mujoco)]
  for c in args.config:
    cmd += ["--config", c]
  if args.quick:
    cmd += ["--quick"]
  rc, text = _run(cmd)
  rpt = os.path.join(out_dir, "report.json")
  if not os.path.exists(rpt):
    return [Item("FAIL", "safety", "safety_check.py ran", _tail(text, 4))]
  with open(rpt, encoding="utf-8") as f:
    j = json.load(f)
  items = [Item("PASS" if j["overall"] == "PASS" else "FAIL", "safety",
                "safety_check.py overall", f"{j['overall']} (report: {out_dir}/report.md)")]
  for row in j["scenarios"]:
    bad = [r for r in row.get("results", []) if r["status"] == "FAIL"]
    if bad and row.get("required", True):
      items.append(Item("FAIL", "safety", f"required scenario {row['name']}",
                        "; ".join(f"{r['name']}={r['value']:.3g}" for r in bad[:3] if r["value"] is not None)))
    elif row.get("error") and row.get("required", True):
      items.append(Item("FAIL", "safety", f"required scenario {row['name']}", str(row["error"])[:120]))
  stage = [row for row in j["scenarios"] if row["name"].startswith("stage") and row.get("results")]
  if not stage:
    items.append(Item("WARN", "safety", "stage show", "no stage scenario was run"))
  for row in stage:
    surv = next((r for r in row["results"] if r["name"] == "survival_rate"), None)
    if surv and row["name"] != "stage_nominal":
      items.append(Item("PASS" if surv["status"] == "PASS" else "WARN", "safety",
                        f"{row['name']} survival", surv["detail"].split(" (")[0]))
  margin, first_bad = latency_margin_ms(j["scenarios"])
  if margin is None:
    items.append(Item("WARN", "safety", "latency margin", "no fixed-latency scenarios in the report"))
  else:
    txt = f"survives up to {margin:.0f} ms" + (f", falls at {first_bad:.0f} ms" if first_bad else "")
    items.append(Item("PASS" if (first_bad is None or first_bad > 40) else "WARN", "safety",
                      "latency margin (want to survive 40 ms)", txt))
  return items


def step_motion(args) -> list:
  if args.skip_sim or not (args.motion and args.train_xml):
    return [Item("SKIP", "motion", "reference motion self-collision", "needs simulation inputs")]
  rc, text = _run([sys.executable, os.path.join(HERE, "safety", "check_motion.py"), "--robot",
                   args.robot, "--train_xml", args.train_xml, "--motion", args.motion])
  keep = [l.strip() for l in text.splitlines()
          if l.startswith(("self-collision", "joint angles")) or "~" in l][:3]
  return [Item("PASS" if rc == 0 else "WARN", "motion", "check_motion.py (self-collision, joint range)",
               " | ".join(keep) or _tail(text, 3))]


def tracked_files(repo: str) -> list:
  rc, out = _git(["ls-files", "-z"], repo)
  return [f for f in out.split("\0") if f] if rc == 0 else []


def _pushed_item(repo: str, branch: str) -> Item:
  """Is HEAD on the remote? Tracking ref first, else ask the remote directly."""
  name = "HEAD is pushed"
  rc, up = _git(["rev-parse", "--abbrev-ref", "@{u}"], repo)
  if rc == 0:
    _, cnt = _git(["rev-list", "--left-right", "--count", "HEAD...@{u}"], repo)
    ahead, behind = (int(x) for x in cnt.split())
    if ahead:
      return Item("FAIL", "source", name, f"{ahead} commit(s) ahead of {up.strip()}")
    return Item("PASS", "source", name,
                f"in sync with {up.strip()}" + (f" ({behind} behind)" if behind else ""))
  # No usable tracking ref (e.g. never fetched): ask the remote.
  _, head_full = _git(["rev-parse", "HEAD"], repo)
  rc, remote = _git(["config", f"branch.{branch}.remote"], repo)
  remote = remote.strip() or "origin"
  rc, ls = _git(["ls-remote", "--heads", remote, branch], repo)
  if rc != 0:
    return Item("WARN", "source", name, f"cannot reach {remote}: check by hand that the commit is pushed")
  sha = ls.split()[0] if ls.strip() else ""
  if not sha:
    return Item("FAIL", "source", name, f"branch {branch} does not exist on {remote}: push it")
  if sha == head_full.strip():
    return Item("PASS", "source", name, f"{remote}/{branch} is at HEAD")
  return Item("FAIL", "source", name, f"{remote}/{branch} is at {sha[:7]}, HEAD is {head_full.strip()[:7]}: push or pull")


def step_source(args) -> list:
  repo = os.path.abspath(args.repo)
  rc, top = _git(["rev-parse", "--show-toplevel"], repo)
  if rc != 0:
    return [Item("FAIL", "source", "git repository", f"{repo} is not a git repo")]
  repo = top.strip()
  out = []
  _, head = _git(["rev-parse", "--short", "HEAD"], repo)
  _, branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], repo)
  head, branch = head.strip(), branch.strip()
  out.append(Item("PASS", "source", "commit", f"{branch} @ {head}"))

  _, st = _git(["status", "--porcelain"], repo)
  modified = [l for l in st.splitlines() if l and not l.startswith("??")]
  untracked = [l for l in st.splitlines() if l.startswith("??")]
  out.append(Item("FAIL" if modified else "PASS", "source", "no uncommitted changes",
                  f"{len(modified)} modified tracked file(s): " + ", ".join(l[3:] for l in modified[:4])
                  if modified else "clean"))
  if untracked:
    out.append(Item("WARN", "source", "untracked files (not in the archive)",
                    ", ".join(l[3:] for l in untracked[:5]) + (" ..." if len(untracked) > 5 else "")))

  out.append(_pushed_item(repo, branch))

  files = tracked_files(repo)
  data = [f for f in files if f.lower().endswith(DATA_SUFFIXES) or "lafan" in f.lower()]
  big = []
  for f in files:
    p = os.path.join(repo, f)
    if os.path.isfile(p) and os.path.getsize(p) > MAX_TRACKED_MB * 1e6:
      big.append(f)
  if big:
    out.append(Item("FAIL", "source", f"no tracked file > {MAX_TRACKED_MB:.0f} MB", ", ".join(big[:4])))
  if data:
    out.append(Item("WARN", "source", "motion/weight files tracked in a PUBLIC repo (LAFAN1 is CC BY-NC-ND)",
                    ", ".join(data[:5]) + (" ..." if len(data) > 5 else "")))
  else:
    out.append(Item("PASS", "source", "no motion/weight files tracked", ""))

  hits = []
  for f in files:
    p = os.path.join(repo, f)
    if not os.path.isfile(p) or os.path.getsize(p) > 2e6 or f.lower().endswith(DATA_SUFFIXES + (".png", ".jpg", ".mp4", ".stl", ".STL")):
      continue
    try:
      with open(p, encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
          for label, rx in SECRET_PATTERNS:
            if rx.search(line):
              hits.append(f"{f}:{ln} ({label})")
    except (UnicodeDecodeError, OSError):
      continue
  out.append(Item("FAIL" if hits else "PASS", "source", "no credentials in tracked files",
                  ", ".join(hits[:5]) if hits else f"{len(files)} files scanned"))

  has_readme = any(f.lower() == "readme.md" for f in files)
  has_req = any(os.path.basename(f).startswith("requirements") or f.endswith(("pyproject.toml", "uv.lock", "Dockerfile"))
                for f in files)
  out.append(Item("PASS" if has_readme else "FAIL", "source", "README.md present", ""))
  out.append(Item("PASS" if has_req else "WARN", "source", "requirements / lock file present", ""))

  os.makedirs(args.out_dir, exist_ok=True)
  zpath = os.path.join(args.out_dir, f"source_{head}.zip")
  rc, text = _git(["archive", "--format=zip", "-o", os.path.abspath(zpath), "HEAD"], repo)
  if rc != 0:
    out.append(Item("FAIL", "source", "git archive builds", _tail(text, 2)))
  else:
    mb = os.path.getsize(zpath) / 1e6
    out.append(Item("PASS" if mb <= MAX_ARCHIVE_MB else "WARN", "source", "source archive (git archive HEAD)",
                    f"{zpath} {mb:.1f} MB, sha256 {sha256(zpath)[:16]}"))
  return out


# ============================================================================
# Report.
# ============================================================================
ICON = {"PASS": "PASS", "FAIL": "FAIL", "WARN": "WARN", "SKIP": "skip", "MANUAL": "TODO"}


def render(items: list, overall: str) -> str:
  lines = [f"=== PRE-SUBMIT: {overall} ==="]
  step = None
  for it in items:
    if it.step != step:
      step = it.step
      lines.append(f"-- {step}")
    lines.append(f"  [{ICON[it.status]:4}] {it.name}" + (f": {it.detail}" if it.detail else ""))
  return "\n".join(lines)


def to_markdown(items: list, overall: str) -> str:
  lines = [f"# Pre-submit check: **{overall}**", "", "| status | step | check | detail |", "|---|---|---|---|"]
  for it in items:
    lines.append(f"| {ICON[it.status]} | {it.step} | {it.name} | {it.detail.replace('|', '/')} |")
  return "\n".join(lines) + "\n"


def parse_args(argv=None):
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--round", type=int, choices=[1, 2], default=1, help="1 = round 1, 2 = final")
  p.add_argument("--deadline", help="ISO time overriding the round's deadline (Bangkok if no zone)")
  p.add_argument("--robot", required=True, help="g1_23, r1 or r1_26")
  p.add_argument("--onnx", required=True)
  p.add_argument("--motion", help="reference ref.npz for the simulation steps")
  p.add_argument("--train_xml", help="training MJCF for the simulation steps")
  p.add_argument("--unitree_mujoco")
  p.add_argument("--spec", help="starter-kit YAML (15 Dec)")
  p.add_argument("--config", action="append", default=[], help="safety_check config overrides")
  p.add_argument("--repo", default=REPO, help="the repository that is being submitted")
  p.add_argument("--workers", type=int, default=1)
  p.add_argument("--quick", action="store_true", help="1 seed per scenario in the safety gate")
  p.add_argument("--skip_sim", action="store_true", help="skip the simulation steps")
  p.add_argument("--out_dir", default="pre_submit_out")
  return p.parse_args(argv)


def main(argv=None) -> int:
  args = parse_args(argv)
  deadline = None
  if args.deadline:
    deadline = dt.datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None:
      deadline = deadline.replace(tzinfo=TZ)
  os.makedirs(args.out_dir, exist_ok=True)
  items = []
  for fn in (lambda: step_deadline(args.round, deadline), lambda: step_onnx(args),
             lambda: step_interface(args), lambda: step_safety(args),
             lambda: step_motion(args), lambda: step_source(args)):
    items += fn()
  items += [Item("MANUAL", "people", m) for m in MANUAL]
  overall = "FAIL" if any(i.status == "FAIL" for i in items) else (
      "PASS with warnings" if any(i.status == "WARN" for i in items) else "PASS")
  print(render(items, overall))
  with open(os.path.join(args.out_dir, "pre_submit.md"), "w", encoding="utf-8") as f:
    f.write(to_markdown(items, overall))
  with open(os.path.join(args.out_dir, "pre_submit.json"), "w", encoding="utf-8") as f:
    json.dump({"overall": overall, "items": [dataclasses.asdict(i) for i in items]}, f, indent=1)
  print(f"\nwrote {args.out_dir}/pre_submit.md and pre_submit.json")
  return 1 if overall == "FAIL" else 0


if __name__ == "__main__":
  raise SystemExit(main())
