"""Print run | iters | survival 0/1/2/3x from every eval_push3/results.csv (numpy/csv only)."""
import csv, glob, os, sys
rows = []
for f in sorted(glob.glob(os.path.expanduser("~/src/G1_choreo_balance/runs/*/eval_push3/results.csv"))):
    d = {}
    for r in csv.DictReader(open(f)):
        d[float(r["push_scale"])] = (float(r["survival_rate"]), float(r.get("bench/err_body_pos", "nan") or "nan") if "bench/err_body_pos" in r else float("nan"))
        lab = r["label"]
    print(f"{lab:24s} " + " / ".join(f"{d[k][0]:.2f}" for k in sorted(d)) + f"   ({os.path.basename(os.path.dirname(os.path.dirname(f)))})")
