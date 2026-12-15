"""Table of every run: 30-seed safety verdicts per screened checkpoint + matrix scores."""
import glob, json, os, re

for link in sorted(glob.glob("runs/thai_pretrain_1214/run_*")):
    name = link.split("run_", 1)[1]
    best = []
    for d in glob.glob(f"{link}/screen/model_*"):
        it = int(d.rsplit("_", 1)[1]); v = {}
        for p in ("ness", "prince"):
            try:
                rep = json.load(open(f"{d}/{p}/summary.json"))["profiles"][p]
            except (OSError, KeyError):
                continue
            v[p] = rep
        if len(v) == 2:
            best.append((it, v))
    print("==", name, len(best), "ckpts")
    for it, v in sorted(best):
        print(it, {p: (r.get("verdict"), r.get("verdict_detail")) if isinstance(r, dict) else r for p, r in v.items()})
    m = f"runs/eval_matrix_1214/{name}_final/score.json"
    if os.path.exists(m):
        s = json.load(open(m)); S = s["summary"]
        c = {r["cell"]: r for r in s["cells"]}
        print("matrix", round(S["nominal"], 1), round(S["robust_mean"], 1), round(S["robust_min"], 1), S["worst"][:3],
              "| hard", c["combined_hard"]["survival"], "push2", c["push_x2.0"]["survival"], "lift", c["nominal"]["lift"])
