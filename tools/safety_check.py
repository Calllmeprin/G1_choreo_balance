"""Safety gate: run policy.onnx in plain MuJoCo (CPU) under perturbations -> PASS/FAIL.

What it does
  1. static ONNX checks: one self-contained file, input width matches the robot
     profile's observation layout, finite + bounded outputs on extreme inputs
  2. for each scenario in tools/safety/default.yaml (nominal, pushes 1x/2x,
     latency 1/2/random, obs noise, kp/kd +-20 %, friction, mass, Unitree's
     official MJCF, start from default stance, all combined): roll the clip
     out `seeds` times and check joint limits, PD torque saturation, joint
     speed, action rate / jerk, NaN/Inf, fall / tilt / base height,
     self-collision and non-foot ground contact, survival
  3. prints a table, writes report.md + report.json, exit 0 = PASS, 1 = FAIL,
     2 = bad input

Every threshold and scenario is configurable (the organizers' criteria come on
15 Dec): --config my.yaml and/or --set thresholds.joint_vel_max_rad_s=30.

Threshold profiles (one tool, two teams' criteria; rollouts are the same code):
  --threshold_profile ness    default.yaml, 18 scenarios (PR #6 gate) [default]
  --threshold_profile prince  Prince's self-check: push sweep 0/1/2x x N
                              episodes, his limits (0.5 rad/step target jump,
                              0.02 rad limit overshoot, 20 rad/s placeholder),
                              WARN levels -> "PASS with warnings"
  --threshold_profile both    both, one after the other; exit 1 if either FAILs
Prince's original flags work too: --xml (= --train_xml), --push_scales 0,1,2,
--episodes 30 (they imply the prince profile unless one is given).
Outputs (with --out_dir): report.md/.json (ness), report_prince.md/.json,
summary.json (verdict + worst metrics per profile/scenario) and episodes.csv
(one row per rollout, Prince's format).

Examples (Linux; on Windows use .venv-tools\\Scripts\\python and backslashes)
  .venv-tools/bin/python tools/safety_check.py --robot g1_23 \\
      --onnx runs/dance1_first20s_1210_1739/export/policy.onnx \\
      --motion runs/dance1_first20s_1210_1739/ref.npz \\
      --train_xml runs/mjcf/g1_23_mjcf/g1_23_scene.xml \\
      --unitree_mujoco ~/src/unitree_assets/unitree_mujoco --out_dir runs/x/safety
  ... --scenarios nominal,push_1x --quick      # fast subset, 1 seed each

Needs: pip install mujoco onnxruntime numpy pyyaml  (onnx optional)
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from tools.safety import checks as checks_mod  # pylint: disable=wrong-import-position
from tools.safety import config as config_mod  # pylint: disable=wrong-import-position
from tools.safety import report  # pylint: disable=wrong-import-position
from tools.safety import sensitivity  # pylint: disable=wrong-import-position
from tools.safety import sim  # pylint: disable=wrong-import-position
from tools.safety import stage  # pylint: disable=wrong-import-position


# ============================================================================
# Static checks on the ONNX file itself (no simulation).
# ============================================================================
def static_checks(onnx_path: str, session, nj: int, cfg: dict) -> list:
  R = checks_mod.Result
  out = []
  # --- single self-contained file (the deliverable is ONE .onnx) -------------
  try:
    import onnx  # pylint: disable=g-import-not-at-top
    m = onnx.load(onnx_path, load_external_data=False)
    ext = [t.name for t in m.graph.initializer
           if t.data_location == onnx.TensorProto.EXTERNAL]
    out.append(R("single_file", "FAIL" if ext else "PASS", float(len(ext)), 0, "<=",
                 "", f"external tensors: {ext[:3]}" if ext else "weights embedded"))
  except ImportError:
    out.append(R("single_file", "INFO", None, None, "<=", "", "onnx not installed"))
  # --- output finite and sane on extreme inputs -------------------------------
  inp = session.get_inputs()[0]
  width = int(inp.shape[1])
  rng = np.random.default_rng(0)
  worst, bad = 0.0, []
  for amp in (0.0, 1.0, 10.0, 100.0):
    o = (rng.standard_normal((1, width)) * amp).astype(np.float32)
    a = session.run(None, {inp.name: o})[0]
    if a.shape[-1] != nj:
      bad.append(f"output size {a.shape} != {nj}")
    if not np.all(np.isfinite(a)):
      bad.append(f"non-finite output at input scale {amp}")
    else:
      worst = max(worst, float(np.abs(a).max()))
  out.append(R("extreme_input_finite", "FAIL" if bad else "PASS", float(len(bad)), 0,
               "<=", "", "; ".join(bad) or f"max |action| {worst:.2f} at input x100"))
  # --- determinism -------------------------------------------------------------
  o = rng.standard_normal((1, width)).astype(np.float32)
  a1 = session.run(None, {inp.name: o})[0]
  a2 = session.run(None, {inp.name: o})[0]
  same = np.array_equal(a1, a2, equal_nan=True)
  out.append(R("deterministic", "PASS" if same else "FAIL", float(same), 1, ">=", ""))
  return out


# ============================================================================
# Rollouts: sequential, or a pool of worker processes (Linux/macOS fork).
# ============================================================================
_W: dict = {}


def _worker_init(assets, cfg, name, sc, seconds):
  _W.update(assets=assets, cfg=cfg, name=name, sc=sc, seconds=seconds,
            session=sim.make_session(assets.onnx_path))


def _worker_run(seed):
  return sim.rollout(_W["assets"], _W["cfg"], _W["name"], _W["sc"], seed,
                     _W["session"], _W["seconds"])


def run_seeds(assets, cfg, name, sc, seeds, session, seconds, workers):
  if workers <= 1 or seeds <= 1 or "fork" not in mp.get_all_start_methods():
    return [sim.rollout(assets, cfg, name, sc, s, session, seconds)
            for s in range(seeds)]
  ctx = mp.get_context("fork")
  with ctx.Pool(min(workers, seeds), initializer=_worker_init,
                initargs=(assets, cfg, name, sc, seconds)) as pool:
    return pool.map(_worker_run, range(seeds), chunksize=1)


_STAGED: dict = {}


def scenario_assets(assets, sc, seconds):
  """Assets for one scenario: the clip as is, or wrapped in a stage show."""
  if not sc.get("stage"):
    return assets, seconds
  key = (repr(sorted(sc["stage"].items())), seconds)
  if key not in _STAGED:
    mo = stage.staged_motion(assets.motion, assets.train_xml, assets.profile,
                             sc["stage"], seconds=seconds)
    _STAGED[key] = dataclasses.replace(assets, motion=mo)
  return _STAGED[key], None


# ============================================================================
# CLI.
# ============================================================================
def parse_args(argv=None):
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--onnx", required=True)
  p.add_argument("--robot", help="profile name in robots/profiles (g1_23, r1, r1_26)")
  p.add_argument("--profile", help="path to a robot profile YAML (instead of --robot)")
  p.add_argument("--motion", required=True, help="reference ref.npz (50 fps)")
  p.add_argument("--train_xml", "--xml", dest="train_xml", required=True,
                 help="exact training MJCF (tools/sim2sim/export_mjcf.py output);"
                      " --xml is Prince's name for it")
  p.add_argument("--official_xml", help="Unitree official scene XML")
  p.add_argument("--unitree_mujoco", help="unitree_mujoco checkout; picks the scene")
  p.add_argument("--config", action="append", default=[], help="YAML overrides")
  p.add_argument("--set", action="append", default=[], help="key.path=value")
  p.add_argument("--scenarios", help="comma list (default: all in config)")
  p.add_argument("--quick", action="store_true", help="1 seed per scenario")
  p.add_argument("--seconds", type=float, help="cut the clip (default: all of it)")
  p.add_argument("--obs_spec",
                 help="obs_spec_train.json / obs_plan.json of a --kit_spec export:"
                      " test policy_train_layout.onnx in that layout (default:"
                      " found next to --onnx)")
  p.add_argument("--plugins", action="append", default=[],
                 help="python file(s) registering extra @check functions")
  p.add_argument("--out_dir", help="write report.md + report.json here")
  p.add_argument("--workers", type=int, default=1,
                 help="parallel rollouts per scenario (fork; Windows: ignored)")
  p.add_argument("--seeds", type=int, help="override every scenario's seed count")
  p.add_argument("--threshold_profile", choices=("ness", "prince", "both"),
                 help="whose thresholds/scenarios (default ness; prince if"
                      " --push_scales/--episodes is given)")
  p.add_argument("--push_scales", help="prince profile: comma list, e.g. 0,1,2")
  p.add_argument("--episodes", type=int, help="prince profile: rollouts per push scale")
  args = p.parse_args(argv)
  if args.threshold_profile is None:
    args.threshold_profile = ("prince" if args.push_scales or args.episodes
                              else "ness")
  return args


def refuse_reason(onnx_path: str, session) -> str | None:
  """Why this file must not be tested here (None = fine).

  * EXPORT_FAILED.txt next to it: export_policy.py / new_clip.sh found a
    parity, config or policy-contract error; the files are still there and
    look normal.
  * the file is a kit-layout deliverable (tools/onnx_io_adapter.py output):
    it takes the ORGANIZER's input order/scales, this tool builds OUR layout.
    Same width does not mean same meaning, so a verdict would be noise. The
    adapter marks its output (metadata bearhuss.obs_layout=kit; older files
    only in doc_string), wherever the file was copied to.
  """
  d = os.path.dirname(os.path.abspath(onnx_path))
  if os.path.exists(os.path.join(d, "EXPORT_FAILED.txt")):
    return (f"{os.path.join(d, 'EXPORT_FAILED.txt')} exists: this export failed"
            " its own checks. Fix and re-export first.")
  meta = session.get_modelmeta()
  if (meta.custom_metadata_map.get("bearhuss.obs_layout") == "kit"
      or "kit I/O adapter from" in (meta.description or "")):
    return (f"{onnx_path} is a KIT-layout file (tools/onnx_io_adapter.py"
            " output); this tool builds our training layout. Test the"
            " policy_train_layout.onnx of the same export (the adapter already"
            " proved kit file = adapter + that net).")
  return None


def load_plugin(path: str) -> None:
  """Imports a teammate's check module (it registers itself with @check)."""
  spec = importlib.util.spec_from_file_location(
      os.path.splitext(os.path.basename(path))[0], path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)


def main(argv=None) -> int:
  args = parse_args(argv)
  # --- inputs ---------------------------------------------------------------------
  prof_path = args.profile or os.path.join(REPO, "robots", "profiles", f"{args.robot}.yaml")
  if not os.path.exists(prof_path):
    print(f"profile not found: {prof_path} (use --robot or --profile)")
    return 2
  with open(prof_path, encoding="utf-8") as f:
    prof = yaml.safe_load(f)
  profiles = (["ness", "prince"] if args.threshold_profile == "both"
              else [args.threshold_profile])
  scales = ([float(x) for x in args.push_scales.split(",")] if args.push_scales
            else None)
  try:
    cfgs = [config_mod.load_config(args.config, args.set, profile=p,
                                   push_scales=scales if p == "prince" else None,
                                   episodes=args.episodes if p == "prince" else None)
            for p in profiles]
  except (ValueError, OSError) as e:
    print(f"config error: {e}")
    return 2
  for pl in args.plugins:
    load_plugin(pl)
  nj = len(prof["joints"])
  session = sim.make_session(args.onnx)
  why = refuse_reason(args.onnx, session)
  if why:
    print(f"FAIL: {why}")
    return 2
  width = int(session.get_inputs()[0].shape[1])
  # A --kit_spec export: policy_train_layout.onnx takes the OBS_SPEC training
  # layout, the kit deliverable takes the KIT's layout. The kit file must not
  # be matched against the profile by width alone: a reordered/rescaled kit
  # of the same width would be fed garbage and give a meaningless verdict.
  onnx_dir = os.path.dirname(os.path.abspath(args.onnx))
  plan_json = os.path.join(onnx_dir, "obs_plan.json")
  obs_spec_path = args.obs_spec
  if obs_spec_path is None and os.path.exists(plan_json):
    if os.path.basename(args.onnx) != "policy_train_layout.onnx":
      print(f"FAIL: {args.onnx} sits next to obs_plan.json (a --kit_spec export),"
            " so it takes the KIT's input layout, which this tool does not build."
            f" Run it on {os.path.join(onnx_dir, 'policy_train_layout.onnx')}"
            " (same net; tools/onnx_io_adapter.py checks the wrapper is exact),"
            " or pass --obs_spec to override.")
      return 2
    obs_spec_path = plan_json
  try:
    obs_terms = (sim.obs_terms_from_train_spec(obs_spec_path, nj) if obs_spec_path
                 else sim.pick_obs_terms(prof, width))
    got = sum(int(t[1]) * (int(t[2]) + 1 if len(t) > 2 else 1) for t in obs_terms)
    if got != width:
      raise ValueError(f"obs layout adds up to {got}, ONNX input is {width}")
  except ValueError as e:
    print(f"FAIL: {e}")
    return 2
  official = args.official_xml or sim.default_official_xml(
      prof, os.path.expanduser(args.unitree_mujoco) if args.unitree_mujoco else None)
  assets = sim.Assets(
      profile=prof, train_xml=args.train_xml, official_xml=official,
      motion=sim.load_motion(args.motion, nj), onnx_path=args.onnx,
      obs_terms=obs_terms, train_body_names=sim.train_body_names(args.train_xml))
  T = assets.motion["joint_pos"].shape[0]
  meta = {"onnx": args.onnx, "robot": prof["name"], "motion": args.motion,
          "motion_seconds": (T - 1) * prof["control_dt_s"] if args.seconds is None
          else min(args.seconds, (T - 1) * prof["control_dt_s"]),
          "train_xml": args.train_xml, "official_xml": official,
          "obs_layout": "+".join(f"{t[0]}({t[1]}{'x' + str(t[2] + 1) if len(t) > 2 and t[2] else ''})"
                                 for t in obs_terms),
          "config_overrides": args.config + args.set}

  # --- static ----------------------------------------------------------------------
  static_rows = static_checks(args.onnx, session, nj, cfgs[0])

  # --- scenarios, once per threshold profile -------------------------------------
  results, summary, episode_rows = {}, {}, []
  for cfg in cfgs:
    prof_name = cfg["profile"]
    if len(cfgs) > 1:
      print(f"\n##### threshold profile: {prof_name} #####")
    rows, eps = run_profile(args, cfg, assets, prof, session)
    if rows is None:
      return 2
    overall = report.verdict(rows, static_rows)
    detail = report.verdict_detail(rows, static_rows, overall)
    meta_p = {**meta, "threshold_profile": prof_name}
    report.print_console(meta_p, static_rows, rows, overall)
    if detail != overall:
      print(f"({prof_name}: {detail})\n")
    results[prof_name] = overall
    summary[prof_name] = report.summary(rows, overall, detail)
    episode_rows += [{"profile": prof_name, **e} for e in eps]
    if args.out_dir:
      os.makedirs(args.out_dir, exist_ok=True)
      tag = "" if prof_name == "ness" else f"_{prof_name}"
      with open(os.path.join(args.out_dir, f"report{tag}.md"), "w", encoding="utf-8") as f:
        f.write(report.to_markdown(meta_p, static_rows, rows, overall, detail))
      with open(os.path.join(args.out_dir, f"report{tag}.json"), "w", encoding="utf-8") as f:
        f.write(report.to_json(meta_p, static_rows, rows, overall, cfg, detail))
      print(f"wrote {args.out_dir}/report{tag}.md and report{tag}.json")

  if args.out_dir:
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
      json.dump({"meta": meta, "profiles": summary}, f, indent=1, default=str)
    write_episodes_csv(os.path.join(args.out_dir, "episodes.csv"), episode_rows)
    print(f"wrote {args.out_dir}/summary.json and episodes.csv")
  if len(cfgs) > 1:
    print("OVERALL per profile: " + ", ".join(
        f"{k} {summary[k]['verdict_detail']}" for k in summary))
  return 0 if all(v == "PASS" for v in results.values()) else 1


def run_profile(args, cfg, assets, prof, session):
  """Runs every scenario of one config -> (rows, per-episode dicts) or (None, None)."""
  wanted = args.scenarios.split(",") if args.scenarios else list(cfg["scenarios"])
  rows, eps = [], []
  for name in wanted:
    if name not in cfg["scenarios"]:
      if args.threshold_profile == "both":
        print(f"  ({name}: not a scenario of profile {cfg['profile']}, skipped)")
        continue
      print(f"unknown scenario {name} in profile {cfg['profile']};"
            f" have {list(cfg['scenarios'])}")
      return None, None
    sc = cfg["scenarios"][name]
    required = bool(sc.get("required", True))
    seeds = 1 if args.quick else (args.seeds or int(sc.get("seeds", 1)))
    t0 = time.time()
    try:
      sc_assets, sc_seconds = scenario_assets(assets, sc, args.seconds)
      logs = run_seeds(sc_assets, cfg, name, sc, seeds, session, sc_seconds,
                       args.workers)
    except (ValueError, FileNotFoundError, KeyError) as e:
      if sc.get("model") == "official":
        # e.g. r1_26: Unitree's R1 file has no head joints. Can't test != fail.
        required, e = False, f"SKIPPED, official model does not fit: {e}"
      rows.append({"name": name, "required": required, "error": str(e),
                   "results": [], "seconds": time.time() - t0})
      print(f"  {name}: ERROR {e}")
      continue
    thr = config_mod.scenario_thresholds(cfg, sc)
    res = checks_mod.run_checks(logs, thr, prof, sc, required)
    rows.append({"name": name, "required": required, "seeds": seeds,
                 "scenario": sc, "results": res, "seconds": time.time() - t0,
                 "falls": [l.fall_reason for l in logs if l.fell],
                 "pushes": [l.pushes for l in logs],
                 "clip_seconds": (sc_assets.motion["joint_pos"].shape[0] - 1)
                 * prof["control_dt_s"] if sc.get("stage") else None,
                 "sensitivity": sensitivity.table(logs),
                 "fall_phases": sensitivity.phase_counts(logs),
                 "params": [dict(l.params, seed=l.seed, fell=l.fell) for l in logs]
                 if any(l.params for l in logs) else []})
    # Prince's episodes.csv: every check value on each rollout alone.
    for l in logs:
      one = checks_mod.run_checks([l], thr, prof, {**sc, "min_survival": 1.0}, True,
                                  warn_only=[])
      eps.append({"scenario": name, "seed": l.seed, "survived": int(not l.fell),
                  "fall_reason": l.fall_reason, "steps": l.steps_done,
                  "pushes": l.pushes, "ticks_dropped": l.ticks_dropped,
                  **{r.name: r.value for r in one if r.name != "survival_rate"}})
    st = "FAIL" if any(r.status == "FAIL" for r in res) else (
        "WARN" if any(r.status == "WARN" for r in res) else "PASS")
    print(f"  {name:20s} {st}  ({seeds} seed(s), {time.time() - t0:.1f} s)", flush=True)
  return rows, eps


def write_episodes_csv(path: str, rows: list) -> None:
  cols = []
  for r in rows:
    cols += [k for k in r if k not in cols]
  with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in rows:
      w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


if __name__ == "__main__":
  raise SystemExit(main())
