"""Training launcher: Playground's train.py plus OUR opt-in env changes.

  $PY pipeline/train_hooks.py <the usual train.py flags>

Reads two environment variables, both optional:

  DR=robust | delay,gains,...   domain randomization (see pipeline/dr.py)
  PUSH_MULT=1.5                 scale training push strength (as pypush.sh)

With neither set this is exactly `python -m mujoco_playground.rl.rsl_rl.train`.
Everything is patched in memory; the Playground checkout is never edited.
"""

from __future__ import annotations

import os
import runpy
import sys

# pipeline/ on the path for `import dr`, repo root for `robots`.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import dr  # pylint: disable=g-import-not-at-top,wrong-import-position


def main() -> None:
  # --- 1) Domain randomization (no-op when DR is empty / 'none'). ---
  comps = dr.parse_spec(os.environ.get("DR", ""))
  dr.install_build_hook(comps)
  print(f"[train_hooks] DR={dr.label(comps)}", flush=True)

  # --- 2) Push multiplier, same patch as variants/pypush.sh. Only when the
  #     variable is set, so a plain DR run keeps the training-level pushes. ---
  if os.environ.get("PUSH_MULT"):
    from mujoco_playground.tasks.whole_body.tracking import reset  # pylint: disable=g-import-not-at-top
    m = float(os.environ["PUSH_MULT"])
    orig = reset.PushRobotResetter.__init__

    def _patched(self, velocity_range, *a, **k):
      orig(self, {n: (lo * m, hi * m) for n, (lo, hi) in dict(velocity_range).items()}, *a, **k)
      print(f"[train_hooks] push range x{m}", flush=True)

    reset.PushRobotResetter.__init__ = _patched

  # --- 3) Hand over to Playground's trainer with the original flags. ---
  sys.argv = ["train"] + sys.argv[1:]
  runpy.run_module("mujoco_playground.rl.rsl_rl.train", run_name="__main__",
                   alter_sys=True)


if __name__ == "__main__":
  main()
