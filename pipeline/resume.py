"""Checkpoint bookkeeping for auto-resume (pipeline/new_clip.sh AUTO_RESUME / RESUME_RUN).

  $PY pipeline/resume.py latest <run>/train      -> "<path> <iter>" of the newest LOADABLE ckpt
  $PY pipeline/resume.py iter   <ckpt.pt>        -> the ckpt's iteration counter
  $PY pipeline/resume.py plan   <run> <start_iter> <iters>
                                                 -> "<resume_path|-> <remaining>" (remaining 0 = done)

Iteration accounting (rsl_rl OnPolicyRunner, checked 11 Dec on the venv's rsl_rl):
  * model_<it>.pt holds iter=it, saved AFTER update `it` finished.
  * learn(n) after a load runs it = iter .. iter+n-1, i.e. iteration `iter` is
    done once more (same as every warm start today: 2999 + 500 -> model_3498).
  * so a run asked for ITERS iterations from start iter S ends at
    last = S + ITERS - 1, and from a ckpt at iter c we still need last + 1 - c.

Why "loadable": a kill/power cut during torch.save leaves a truncated newest
file. We try torch.load newest-first and skip broken ones (they are renamed
*.pt.broken so the next lookup and the `find model_*.pt` in new_clip.sh
ignore them).

torch only, no MuJoCo: runs on CPU in ~1 s per checkpoint.
"""

from __future__ import annotations

import os
import re
import sys

_CKPT_RE = re.compile(r"^model_(\d+)\.pt$")


def list_ckpts(train_dir: str) -> list[tuple[int, str]]:
  """(number in file name, path), newest first. Recursive: rsl_rl may nest."""
  out = []
  for root, _, files in os.walk(train_dir):
    for f in files:
      m = _CKPT_RE.match(f)
      if m:
        out.append((int(m.group(1)), os.path.join(root, f)))
  return sorted(out, reverse=True)


def ckpt_iter(path: str) -> int:
  """Iteration counter stored in the checkpoint (raises if unreadable)."""
  import torch  # pylint: disable=g-import-not-at-top
  d = torch.load(path, map_location="cpu", weights_only=False)
  if "actor_state_dict" not in d or "iter" not in d:
    raise ValueError(f"{path}: not an rsl_rl checkpoint (keys {sorted(d)[:6]})")
  return int(d["iter"])


def latest_loadable(train_dir: str, quarantine: bool = True) -> tuple[str, int] | None:
  for _, path in list_ckpts(train_dir):
    try:
      return path, ckpt_iter(path)
    except Exception as e:  # pylint: disable=broad-except
      print(f"[resume] skip unreadable {path}: {type(e).__name__}: {e}", file=sys.stderr)
      if quarantine:
        os.replace(path, path + ".broken")
  return None


def plan(run: str, start_iter: int, iters: int) -> tuple[str | None, int]:
  """What to do next for a run: (resume_path or None, iterations still to run)."""
  last = start_iter + iters - 1
  found = latest_loadable(os.path.join(run, "train"))
  if found is None:
    return None, iters                     # nothing of ours yet: start over
  path, it = found
  # it == last: the final model is on disk, training is complete.
  return path, (0 if it >= last else last + 1 - it)


def main(argv: list[str]) -> int:
  if len(argv) < 3:
    print(__doc__)
    return 2
  cmd = argv[1]
  if cmd == "latest":
    found = latest_loadable(argv[2])
    if found is None:
      return 1
    print(f"{found[0]} {found[1]}")
  elif cmd == "iter":
    print(ckpt_iter(argv[2]))
  elif cmd == "plan":
    path, rem = plan(argv[2], int(argv[3]), int(argv[4]))
    print(f"{path or '-'} {rem}")
  else:
    print(__doc__)
    return 2
  return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv))
