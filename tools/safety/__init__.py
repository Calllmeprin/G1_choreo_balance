"""Safety gate for policy.onnx: CPU MuJoCo rollouts + PASS/FAIL checks.

Modules:
  config.py   default.yaml + --config/--set overrides
  sim.py      MuJoCo rollout with perturbations (needs mujoco, onnxruntime)
  checks.py   check registry (numpy only) -- add your own with @check
  report.py   console / markdown / JSON output
CLI: tools/safety_check.py
"""
