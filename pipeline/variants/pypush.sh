#!/usr/bin/env bash
# Drop-in "python" for new_clip.sh (PY=this script). When asked to run the
# training module, it first scales the push strength of PushRobotResetter by
# PUSH_MULT (default 1.5) in memory only -- no change to the Playground repo.
# Every other invocation (prep, eval, render, export) is passed straight through.
REAL="${REAL_PY:-$HOME/mujoco_playground/.venv/bin/python}"
if [[ "${1:-}" == "-m" && "${2:-}" == "mujoco_playground.rl.rsl_rl.train" ]]; then
  shift 2
  exec "$REAL" -c "
import os, sys, runpy
from mujoco_playground.tasks.whole_body.tracking import reset
m = float(os.environ.get('PUSH_MULT', '1.5'))
_orig = reset.PushRobotResetter.__init__
def _patched(self, velocity_range, *a, **k):
    _orig(self, {n: (lo * m, hi * m) for n, (lo, hi) in dict(velocity_range).items()}, *a, **k)
    print(f'[pypush] push range x{m}: {self._velocity_range}', flush=True)
reset.PushRobotResetter.__init__ = _patched
sys.argv = ['train'] + sys.argv[1:]
runpy.run_module('mujoco_playground.rl.rsl_rl.train', run_name='__main__', alter_sys=True)
" "$@"
fi
exec "$REAL" "$@"
