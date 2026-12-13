"""Run the test-motion set through safety_check (CPU) and/or print benchmark cmds.

  # one policy per case (single-clip policies), CPU safety gate:
  python tools/testset/run_testset.py --manifest ~/clips/testset/g1_23/manifest.json \
      --robot g1_23 --train_xml runs/mjcf/g1_23_mjcf/g1_23_scene.xml \
      --policy_map my_policies.yaml --out runs/testset_1211

  # one multi-clip policy for every case:
  ... --onnx runs/multiclip/export/policy.onnx

  # GPU benchmark commands only (eval/benchmark.py needs the .pt checkpoint):
  ... --benchmark_ckpt runs/x/train/model_2999.pt --dry_run

my_policies.yaml:
  push_dance1_scripted: runs/dance1_first20s_1210_1739/export/policy.onnx
  # or with the ref.npz the policy was trained on (when the case has no npz):
  push_dance1_fastest: {onnx: .../policy.onnx, npz: .../ref.npz}

What it adds on top of safety_check: per case a config with the case's
scripted pushes as scenario `scripted_push` (push_schedule, 1 seed, required),
then one summary table over all cases: <out>/summary.md + summary.csv.
Exit 0 = every case PASS, 1 = some FAIL, 2 = nothing ran.

Cases without a policy (or without a ref.npz) are listed as SKIP: a single-
clip tracking policy can only be scored on the motion it was trained on.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def scenario_status(sc: dict) -> str:
  st = [r["status"] for r in sc.get("results", [])]
  if "FAIL" in st:
    return "FAIL" if sc.get("required", True) else "WARN"
  return "PASS"


def case_config(case: dict, out_dir: str) -> tuple[str | None, list[str]]:
  """Writes the safety_check --config for the case. Returns (path, scenarios)."""
  scen = list(case.get("scenarios") or ["nominal"])
  if not case.get("push_schedule"):
    return None, scen
  cfg = {"scenarios": {"scripted_push": {
      "required": True, "seeds": 1, "push_schedule": case["push_schedule"]}}}
  path = os.path.join(out_dir, "testset_config.yaml")
  with open(path, "w") as f:
    yaml.safe_dump(cfg, f)
  return path, scen + ["scripted_push"]


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--manifest", required=True)
  ap.add_argument("--robot", required=True, help="safety profile (g1_23, r1, r1_26)")
  ap.add_argument("--train_xml", required=True)
  ap.add_argument("--onnx", help="one policy for all cases (multi-clip)")
  ap.add_argument("--policy_map", help="YAML case_id -> onnx | {onnx, npz}")
  ap.add_argument("--cases", help="comma list of case ids")
  ap.add_argument("--category", help="only this category")
  ap.add_argument("--out", required=True)
  ap.add_argument("--python", default=sys.executable,
                  help="python with mujoco + onnxruntime for safety_check")
  ap.add_argument("--quick", action="store_true", help="1 seed per scenario")
  ap.add_argument("--set", action="append", default=[], help="passed to safety_check")
  ap.add_argument("--benchmark_ckpt", help="print eval/benchmark.py commands for it")
  ap.add_argument("--dry_run", action="store_true", help="print commands only")
  a = ap.parse_args(argv)

  with open(os.path.expanduser(a.manifest)) as f:
    man = json.load(f)
  pmap = {}
  if a.policy_map:
    with open(a.policy_map) as f:
      pmap = yaml.safe_load(f) or {}
  want = set(a.cases.split(",")) if a.cases else None
  out_root = os.path.abspath(a.out)
  os.makedirs(out_root, exist_ok=True)
  rows = []

  for case in man["cases"]:
    cid = case["id"]
    if (want and cid not in want) or (a.category and case["category"] != a.category):
      continue
    ent = pmap.get(cid, a.onnx)
    onnx = ent.get("onnx") if isinstance(ent, dict) else ent
    npz = (ent.get("npz") if isinstance(ent, dict) else None) or case.get("npz")
    row = {"category": case["category"], "case": cid,
           "duration_s": case["duration_s"], "pushes": len(case["push_schedule"]),
           "status": "SKIP", "detail": ""}
    if a.benchmark_ckpt and npz:
      # GPU, Playground venv; random pushes only (no scripted pushes there yet)
      print(f"[benchmark] python eval/benchmark.py --motion={npz}"
            f" --checkpoints={a.benchmark_ckpt} --push_scales=0,1,2"
            f" --episode_secs={max(1.0, case['duration_s'] - 0.5):.1f}"
            f" --device=cuda:0 --out_dir={out_root}/{cid}/benchmark"
            + (f" --seams={case['dir']}/motion.seams.json" if case.get("seams_s") else ""))
    if not onnx or not npz:
      row["detail"] = "no policy" if not onnx else "no ref.npz (build with --npz)"
      rows.append(row)
      continue
    d = os.path.join(out_root, cid)
    os.makedirs(d, exist_ok=True)
    cfg_path, scen = case_config(case, d)
    cmd = [a.python, os.path.join(REPO, "tools", "safety_check.py"),
           "--robot", a.robot, "--onnx", os.path.expanduser(onnx),
           "--motion", os.path.expanduser(npz), "--train_xml", a.train_xml,
           "--scenarios", ",".join(scen), "--out_dir", d]
    if cfg_path:
      cmd += ["--config", cfg_path]
    if a.quick:
      cmd.append("--quick")
    for s in a.set:
      cmd += ["--set", s]
    print("[safety] " + " ".join(cmd))
    if a.dry_run:
      row["status"], row["detail"] = "DRY", ""
      rows.append(row)
      continue
    with open(os.path.join(d, "safety.log"), "w") as log:
      subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    try:
      with open(os.path.join(d, "report.json")) as f:
        rep = json.load(f)
    except FileNotFoundError:
      row["status"], row["detail"] = "ERROR", f"see {d}/safety.log"
      rows.append(row)
      continue
    per = {s["name"]: scenario_status(s) for s in rep["scenarios"]}
    falls = {s["name"]: len(s.get("falls", [])) for s in rep["scenarios"]}
    row["status"] = rep["overall"]
    row["detail"] = " ".join(f"{k}:{v}" + (f"(falls {falls[k]})" if falls[k] else "")
                             for k, v in per.items())
    rows.append(row)
    print(f"  -> {cid}: {row['status']}  {row['detail']}")

  with open(os.path.join(out_root, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["case"])
    w.writeheader()
    w.writerows(rows)
  with open(os.path.join(out_root, "summary.md"), "w") as f:
    f.write("| category | case | s | pushes | status | scenarios |\n|---|---|---|---|---|---|\n")
    for r in rows:
      f.write(f"| {r['category']} | {r['case']} | {r['duration_s']:.0f} |"
              f" {r['pushes']} | {r['status']} | {r['detail']} |\n")
  print(open(os.path.join(out_root, "summary.md")).read())
  ran = [r for r in rows if r["status"] in ("PASS", "FAIL")]
  if not ran:
    return 2
  return 1 if any(r["status"] == "FAIL" for r in ran) else 0


if __name__ == "__main__":
  sys.exit(main())
