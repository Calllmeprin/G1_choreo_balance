#!/usr/bin/env python3
"""usage_monitor.py — lightweight GPU/CPU/RAM logger for NUBNIB training runs.

Stdlib only (runs with /usr/bin/python3, no venv needed). One nvidia-smi call
per sample, so the cost is negligible next to training.

Usage:
  # live view in a terminal (Ctrl-C to stop), also log to CSV
  python3 tools/usage_monitor.py --out runs/usage_$(date +%m%d_%H%M).csv

  # background logger (what new_clip.sh does with MONITOR=1)
  python3 tools/usage_monitor.py --out RUN/usage.csv --interval 5 --quiet &

  # summarise a finished log (mean / p95 / max, % of time throttled)
  python3 tools/usage_monitor.py --summary RUN/usage.csv [--json RUN/usage_summary.json]

Columns worth reading:
  gpu_util     % of time a kernel was running. NOT "how full the GPU is":
               92% util can still mean small kernels. Look at power too.
  power_w      laptop cap is ~100 W. Near the cap + pwr_cap=1 => GPU is
               already power-limited; more parallel work will not add speed.
  pwr_cap      1 if clocks are held back by the power limit (SW power cap).
  therm        1 if clocks are held back by temperature (HW or SW thermal).
  vram_used_mb includes every process; the per-process list is in gpu_procs.
  cpu_max_core busiest single core. ~100 while GPU < 90% => the Python
               training loop is CPU (launch) bound, not GPU bound.
"""
import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime

# nvidia-smi fields, in order. clocks_event_reasons is a bitmask:
#   0x04 = SW power cap, 0x20 = SW thermal, 0x40 = HW thermal, 0x08 = HW slowdown.
GPU_FIELDS = [
    "utilization.gpu", "utilization.memory", "memory.used", "memory.total",
    "temperature.gpu", "power.draw", "enforced.power.limit", "clocks.sm",
    "clocks.max.sm", "clocks_event_reasons.active",
]
COLUMNS = [
    "time", "gpu_util", "mem_bw_util", "vram_used_mb", "vram_total_mb", "temp_c",
    "power_w", "power_cap_w", "sm_mhz", "sm_max_mhz", "pwr_cap", "therm",
    "cpu_total", "cpu_max_core", "ram_used_gb", "swap_used_gb", "n_gpu_procs",
    "gpu_procs",
]


def _num(s):
    """nvidia-smi prints '[N/A]' for missing fields; map those to ''."""
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        return int(s, 16) if s.startswith("0x") else ""


def read_gpu():
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}",
         "--format=csv,noheader,nounits", "-i", "0"],
        capture_output=True, text=True, timeout=10).stdout.strip()
    vals = [_num(v) for v in out.split(",")]
    d = dict(zip(GPU_FIELDS, vals))
    reasons = int(d["clocks_event_reasons.active"] or 0)
    # Per-process VRAM: "pid:MiB" list, so you can see who is sharing the GPU.
    # n_gpu_procs counts python processes only (training/eval, also inside
    # docker); the desktop app / Xorg also hold small GPU contexts.
    lines = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
    procs, n_py = [], 0
    for ln in lines:
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) < 3:
            continue
        procs.append(f"{parts[0]}:{parts[1]}")
        n_py += "python" in parts[2]
    return {
        "gpu_util": d["utilization.gpu"], "mem_bw_util": d["utilization.memory"],
        "vram_used_mb": d["memory.used"], "vram_total_mb": d["memory.total"],
        "temp_c": d["temperature.gpu"], "power_w": d["power.draw"],
        "power_cap_w": d["enforced.power.limit"], "sm_mhz": d["clocks.sm"],
        "sm_max_mhz": d["clocks.max.sm"],
        "pwr_cap": int(bool(reasons & 0x04)),
        "therm": int(bool(reasons & (0x20 | 0x40 | 0x08))),
        "n_gpu_procs": n_py, "gpu_procs": " ".join(procs),
    }


def read_cpu_times():
    """Return {cpu_name: (busy, total)} jiffies from /proc/stat."""
    res = {}
    with open("/proc/stat") as f:
        for line in f:
            if not line.startswith("cpu"):
                break
            name, *v = line.split()
            v = list(map(int, v))
            idle = v[3] + v[4]  # idle + iowait
            res[name] = (sum(v) - idle, sum(v))
    return res


def cpu_usage(prev, cur):
    """Total CPU % and busiest single core % between two /proc/stat snapshots."""
    def pct(a, b):
        db, dt = b[0] - a[0], b[1] - a[1]
        return 100.0 * db / dt if dt > 0 else 0.0
    total = pct(prev["cpu"], cur["cpu"])
    cores = [pct(prev[k], cur[k]) for k in cur if k != "cpu" and k in prev]
    return round(total, 1), round(max(cores, default=0.0), 1)


def read_mem():
    m = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            m[k] = int(v.split()[0])  # kB
    gb = 1024 * 1024
    return (round((m["MemTotal"] - m["MemAvailable"]) / gb, 2),
            round((m["SwapTotal"] - m["SwapFree"]) / gb, 2))


def monitor(args):
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))  # clean exit from new_clip.sh
    new = not os.path.exists(args.out) if args.out else False
    fh = open(args.out, "a", newline="") if args.out else None
    w = csv.DictWriter(fh, fieldnames=COLUMNS) if fh else None
    if w and new:
        w.writeheader()
    prev = read_cpu_times()
    time.sleep(min(1.0, args.interval))  # first CPU delta needs two snapshots
    n = 0
    try:
        while not stop:
            cur = read_cpu_times()
            row = {"time": datetime.now().strftime("%H:%M:%S")}
            try:
                row.update(read_gpu())
            except Exception as e:  # never kill the training run over a failed sample
                print(f"[usage_monitor] nvidia-smi failed: {e}", file=sys.stderr)
            row["cpu_total"], row["cpu_max_core"] = cpu_usage(prev, cur)
            row["ram_used_gb"], row["swap_used_gb"] = read_mem()
            prev = cur
            if w:
                w.writerow(row)
                fh.flush()
            if not args.quiet:
                if n % 20 == 0:
                    print(" time     gpu%  vram(GB)   temp  power(W)  MHz  cap thr  cpu% core%  ram(GB) procs")
                print(f"{row['time']}  {row.get('gpu_util', '?'):>4}  "
                      f"{_gb(row.get('vram_used_mb'))}/{_gb(row.get('vram_total_mb'))}  "
                      f"{row.get('temp_c', '?'):>4}C  {row.get('power_w', '?'):>5}/{row.get('power_cap_w', '?'):<5} "
                      f"{row.get('sm_mhz', '?'):>5}  {row.get('pwr_cap', '?'):>2} {row.get('therm', '?'):>3}  "
                      f"{row['cpu_total']:>4} {row['cpu_max_core']:>5}  {row['ram_used_gb']:>6}  "
                      f"{row.get('n_gpu_procs', '?')}", flush=True)
            n += 1
            # Sleep in small steps so SIGTERM is handled promptly.
            t_end = time.time() + args.interval
            while time.time() < t_end and not stop:
                time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        if fh:
            fh.close()


def _gb(mb):
    return f"{mb / 1024:4.1f}" if isinstance(mb, float) else "  ? "


def summarize(path):
    """Mean / p95 / max per numeric column + % of samples throttled."""
    rows = list(csv.DictReader(open(path)))
    out = {"samples": len(rows), "first": rows[0]["time"] if rows else "",
           "last": rows[-1]["time"] if rows else ""}
    for col in ["gpu_util", "vram_used_mb", "temp_c", "power_w", "sm_mhz",
                "cpu_total", "cpu_max_core", "ram_used_gb", "n_gpu_procs"]:
        v = sorted(float(r[col]) for r in rows if r.get(col) not in ("", None))
        if v:
            out[col] = {"mean": round(sum(v) / len(v), 1),
                        "p95": v[min(len(v) - 1, int(0.95 * len(v)))], "max": v[-1]}
    for col in ["pwr_cap", "therm"]:
        v = [float(r[col]) for r in rows if r.get(col) not in ("", None)]
        if v:
            out[f"pct_time_{col}"] = round(100 * sum(v) / len(v), 1)
    # Share of samples where another process was on the GPU too. Concurrent
    # jobs time-slice the GPU: a 16-world eval next to training measured
    # +50% iteration time on 2026-12-10.
    v = [float(r["n_gpu_procs"]) for r in rows if r.get("n_gpu_procs") not in ("", None)]
    if v:
        out["pct_time_shared_gpu"] = round(100 * sum(x > 1 for x in v) / len(v), 1)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", help="CSV to append samples to")
    p.add_argument("--interval", type=float, default=2.0, help="seconds between samples")
    p.add_argument("--quiet", action="store_true", help="no live table (background use)")
    p.add_argument("--summary", metavar="CSV", help="summarise an existing log and exit")
    p.add_argument("--json", help="with --summary: also write the summary here")
    a = p.parse_args()
    if a.summary:
        s = summarize(a.summary)
        print(json.dumps(s, indent=1))
        if a.json:
            json.dump(s, open(a.json, "w"), indent=1)
        return
    monitor(a)


if __name__ == "__main__":
    main()
