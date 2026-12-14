"""Training launcher: Playground's train.py plus OUR opt-in env changes.

  $PY pipeline/train_hooks.py <the usual train.py flags>

Reads two environment variables, both optional:

  DR=robust | delay,gains,...   domain randomization (see pipeline/dr.py)
  PUSH_MULT=1.5                 scale training push strength (as pypush.sh)
  RESUME_FULL=1                 on --resume_path also load the critic (auto-resume
                                of the same run; set by new_clip.sh, not by hand)
  FEET_Z_TERM=0.12              opt-in: also end a training episode when a
                                FOOT is this far (m) off the reference height.
                                The task's 0.25 m lets a policy keep both feet
                                down in slow single-leg poses and still survive.
                                Hands and eval keep the task's 0.25 m.
  FEET_XY_TERM=0.15             opt-in: same for horizontal FOOT position (m,
                                2D, anchor-relative). The task has no such
                                termination, so a crossed step can be skipped.
  FEET_GAP_TERM=0.09            opt-in: same for the left-minus-right foot
                                vector (xy). XY alone lets the error split over
                                both feet, so a 4 cm crossing was never forced.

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

  # --- 3) RESUME_FULL=1 (set by new_clip.sh when it resumes ITS OWN run):
  #     train.py hard-codes critic=False on --resume_path because a warm start
  #     means a new motion. Resuming the same run is the same MDP, so keep the
  #     trained critic too; otherwise every resume costs a value-function
  #     re-fit (return dip in the first iterations). ---
  if os.environ.get("RESUME_FULL") == "1":
    from rsl_rl import runners  # pylint: disable=g-import-not-at-top
    orig_load = runners.OnPolicyRunner.load

    def _load_full(self, path, load_cfg=None, *a, **k):
      if load_cfg is not None:
        load_cfg = {**load_cfg, "critic": True}
      print(f"[train_hooks] RESUME_FULL: actor+critic+optimizer+iter from {path}", flush=True)
      return orig_load(self, path, load_cfg, *a, **k)

    runners.OnPolicyRunner.load = _load_full

  # --- 4) FEET_Z_TERM: tighter foot-height termination, opt-in, training only.
  #     ee body order in the task is (left foot, right foot, hands...). ---
  if any(os.environ.get(k) for k in ("FEET_Z_TERM", "FEET_XY_TERM", "FEET_GAP_TERM")):
    from mujoco_playground.tasks.whole_body.tracking import mdp  # pylint: disable=g-import-not-at-top
    feet_thr = float(os.environ.get("FEET_Z_TERM") or "inf")
    xy_thr = float(os.environ.get("FEET_XY_TERM") or "inf")
    gap_thr = float(os.environ.get("FEET_GAP_TERM") or "inf")

    def _feet_term(f, threshold: float, body_indexes: list[int]):
      error = (f["motion/body_pos_relative"][:, body_indexes, -1]
               - f["motion/body_pos_robot"][:, body_indexes, -1]).abs()
      failed = ((error > threshold).any(dim=-1)
                | (error[:, :2] > feet_thr).any(dim=-1))
      xy = (f["motion/body_pos_relative"][:, body_indexes[:2], :2]
            - f["motion/body_pos_robot"][:, body_indexes[:2], :2])
      failed = failed | (xy.norm(dim=-1) > xy_thr).any(dim=-1)
      failed = failed | ((xy[:, 0] - xy[:, 1]).norm(dim=-1) > gap_thr)
      return mdp._bool_to_termination(failed)  # pylint: disable=protected-access

    mdp.termination_bad_motion_body_pos_z_only = _feet_term
    print(f"[train_hooks] foot termination z {feet_thr} m, xy {xy_thr} m, gap {gap_thr} m", flush=True)

  # --- 5) Hand over to Playground's trainer with the original flags. ---
  sys.argv = ["train"] + sys.argv[1:]
  runpy.run_module("mujoco_playground.rl.rsl_rl.train", run_name="__main__",
                   alter_sys=True)


if __name__ == "__main__":
  main()
