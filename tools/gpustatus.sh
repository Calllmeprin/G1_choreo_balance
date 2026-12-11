#!/usr/bin/env bash
# gpustatus: one-shot, READ-ONLY snapshot of the GPU, running trainings and job queues.
#   usage: tools/gpustatus.sh        (or ~/bin/gpustatus -> this file)
# It only reads nvidia-smi, /proc, logs and run dirs: it never starts, stops or edits a job.
# Note on the name: the queue scripts decide "GPU busy" with `pgrep -f 'queue.*\.sh'` and
# `pgrep -f pipeline/new_clip.sh`, so this file must not match those patterns (no "queue" in
# its name) and processes are found by reading /proc, never with pgrep on those patterns.
set +e
shopt -s nullglob

echo "=== gpustatus  $(date '+%F %T')  host=$(hostname)"
echo
echo "--- GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu,fan.speed \
    --format=csv,noheader 2>/dev/null | awk -F', ' '{printf "%s | util %s | mem %s / %s | power %s / %s | temp %sC | fan %s\n",$1,$2,$3,$4,$5,$6,$7,$8}'
  apps=$(nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader 2>/dev/null)
  if [[ -n "$apps" ]]; then echo "compute apps (pid, mem, name):"; echo "$apps" | sed 's/^/  /'
  else echo "compute apps: none"; fi
else
  echo "nvidia-smi not found"
fi
echo

exec python3 - <<'PYEOF'
import os, re, json, time, glob, subprocess

HOME = os.path.expanduser("~")
SELF = os.getpid()
NOW = time.time()

def read(path, maxbytes=None):
    try:
        with open(path, "rb") as f:
            if maxbytes:
                f.seek(0, 2); n = f.tell(); f.seek(max(0, n - maxbytes))
            return f.read().decode("utf-8", "replace")
    except Exception:
        return ""

def procs():
    out = {}
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        pid = int(p)
        if pid == SELF: continue
        try:
            argv = open(f"/proc/{p}/cmdline", "rb").read().split(b"\0")
            argv = [a.decode("utf-8", "replace") for a in argv if a]
            stat = open(f"/proc/{p}/stat").read()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except Exception:
            continue
        if argv: out[pid] = (argv, ppid)
    return out

def qlines(path):
    """Queue-level lines of a (possibly huge) log: streamed, only lines a queue script prints."""
    out = []
    try:
        with open(path, "rb") as f:
            for l in f:
                if l.startswith((b"==", b"skip", b"!!", b"   new_clip", b"   post", b"safety", b"J")):
                    out.append(l.decode("utf-8", "replace").rstrip())
    except Exception:
        pass
    return "\n".join(out)

def script_log(path):
    """LOG=... of a queue script, with $HOME/$REPO/$D-style variables expanded from the script."""
    src = read(path); env = {"HOME": HOME}
    for m in re.finditer(r'^(\w+)="?([^"\n]*?)"?\s*(#.*)?$', src, re.M):
        v = re.sub(r"\$\{?(\w+)\}?", lambda x: env.get(x.group(1), x.group(0)), m.group(2))
        env[m.group(1)] = v
    return env.get("LOG", "")

def etime(pid):
    try: return subprocess.run(["ps", "-o", "etime=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    except Exception: return "?"

def cwd(pid):
    try: return os.readlink(f"/proc/{pid}/cwd")
    except Exception: return ""

def fd1(pid):
    try: return os.readlink(f"/proc/{pid}/fd/1")
    except Exception: return ""

def ancestors(pid, P):
    seen = []
    while pid in P and pid > 1 and len(seen) < 50:
        pid = P[pid][1]; seen.append(pid)
    return seen

def hms(s):
    if s is None or s != s or s < 0: return "?"
    s = int(s); return f"{s//3600}:{s%3600//60:02d}:{s%60:02d}"

def ago(path):
    try: return hms(NOW - os.path.getmtime(path)) + " ago"
    except Exception: return "?"

def is_script(argv, pat):
    """bash/sh running a script file (not `bash -c ...` wrappers)."""
    if not argv or os.path.basename(argv[0]) not in ("bash", "sh"): return None
    for a in argv[1:]:
        if a.startswith("-"):
            if a == "-c": return None
            continue
        return a if re.search(pat, os.path.basename(a)) else None
    return None

P = procs()
trainers = {pid: a for pid, (a, _) in P.items() if any(x.endswith("train_hooks.py") for x in a) and "python" in os.path.basename(a[0])}
newclips = {pid: (a, s) for pid, (a, _) in P.items() for s in [is_script(a, r"^new_clip\.sh$")] if s}
queues = {pid: (a, s) for pid, (a, _) in P.items() for s in [is_script(a, r"queue.*\.sh$")] if s}

def abspath(pid, p): return p if os.path.isabs(p) else os.path.normpath(os.path.join(cwd(pid), p))

# ------------------------------------------------------------------ run-dir log parsing
def parse_runlog(run):
    log = os.path.join(run, "pipeline.log")
    t = read(log, 4_000_000)
    r = {"log": log, "mtime": ago(log)}
    it = re.findall(r"Learning iteration (\d+)/(\d+)", t)
    if it: r["it"], r["it_end"] = int(it[-1][0]), int(it[-1][1])
    for key, pat in [("iter_time", r"Iteration time: ([\d.]+)s"), ("reward", r"Mean reward: ([-\d.]+)"),
                     ("eplen", r"Mean episode length: ([\d.]+)"), ("eta_log", r"\bETA: ([\d:]+)"),
                     ("elapsed_log", r"Time elapsed: ([\d:]+)")]:
        m = re.findall(pat, t)
        if m: r[key] = m[-1]
    m = re.search(r"== train wall time: (\d+)s for (\d+) iters", t)
    if m: r["train_done"] = f"{m.group(1)}s for {m.group(2)} it"
    r["surv"] = re.findall(r"\[(\w+)\] scale=([\d.]+) survival=([\d.]+) body_err=(\S+)", t)[-6:]
    lines = [l for l in t.splitlines() if l.startswith(("==", "[render]", "[export", "safety"))]
    if lines: r["last_step"] = lines[-1][:160]
    # speed from checkpoint mtimes (includes rollout + update + save overhead)
    cks = []
    for f in glob.glob(os.path.join(run, "train", "model_*.pt")):
        m = re.search(r"model_(\d+)\.pt$", f)
        if m: cks.append((int(m.group(1)), os.path.getmtime(f)))
    cks.sort()
    if len(cks) >= 3:
        (i0, t0), (i1, t1) = cks[-min(len(cks), 6)], cks[-1]
        if t1 > t0 and i1 > i0: r["its_ck"] = (i1 - i0) / (t1 - t0)
    return r

def run_from_pid_children(pid):
    """Newest run dir written by a new_clip.sh process (post-training phase)."""
    best = None
    for d in glob.glob(os.path.join(cwd(pid), "runs", "*", "pipeline.log")):
        mt = os.path.getmtime(d)
        if best is None or mt > best[0]: best = (mt, os.path.dirname(d))
    return best[1] if best else None

def queue_of(pid):
    for a in ancestors(pid, P):
        if a in queues: return abspath(a, queues[a][1])
    return None

# ------------------------------------------------------------------ section 2: trainings
print("--- Running trainings")
shown_runs = set()
if not trainers and not newclips:
    print("none")
for pid, argv in sorted(trainers.items()):
    opts = {}
    for a in argv:
        m = re.match(r"--(\w+)=(.*)", a)
        if m: opts[m.group(1)] = m.group(2)
    run = os.path.dirname(opts.get("logdir", "").rstrip("/")) or "?"
    shown_runs.add(run)
    try: maxit = json.loads(opts.get("overrides", "{}")).get("max_iterations")
    except Exception: maxit = None
    nc = next((p for p in ancestors(pid, P) if p in newclips), None)
    clip = os.path.basename(newclips[nc][0][newclips[nc][0].index(newclips[nc][1]) + 1]) if nc and len(newclips[nc][0]) > newclips[nc][0].index(newclips[nc][1]) + 1 else os.path.basename(run)
    r = parse_runlog(run) if run != "?" else {}
    print(f"[train] pid {pid}  elapsed {etime(pid)}  clip {clip}" + (f"  (new_clip pid {nc}, elapsed {etime(nc)})" if nc else ""))
    print(f"  run dir : {run}")
    print(f"  queue   : {queue_of(pid) or '-'}")
    print(f"  resume  : {opts.get('resume_path', '-')}")
    print(f"  max_iterations: {maxit}")
    if "it" in r:
        its = r.get("its_ck") or (1 / float(r["iter_time"]) if r.get("iter_time") else None)
        rem = r["it_end"] - r["it"]
        src = "checkpoint mtimes" if r.get("its_ck") else "log Iteration time"
        print(f"  iter    : {r['it']}/{r['it_end']}  ({rem} left)   reward {r.get('reward','?')}  ep_len {r.get('eplen','?')}")
        print(f"  speed   : {its:.2f} it/s ({src})   ETA {hms(rem/its) if its else '?'}   [log: elapsed {r.get('elapsed_log','?')} ETA {r.get('eta_log','?')}]" if its else "  speed   : ?")
    else:
        print("  iter    : no 'Learning iteration' line yet (starting up / compiling)")
    if r.get("train_done"): print(f"  training finished: {r['train_done']}")
    for s in r.get("surv", []): print(f"  eval    : [{s[0]}] push x{s[1]} survival={s[2]} body_err={s[3]}")
    print(f"  log     : {r.get('log','?')} (updated {r.get('mtime','?')})")
for pid, (argv, script) in sorted(newclips.items()):
    if any(pid in ancestors(t, P) for t in trainers): continue
    run = run_from_pid_children(pid)
    i = argv.index(script)
    args = argv[i + 1:]
    print(f"[new_clip, post-training phase] pid {pid}  elapsed {etime(pid)}  clip {os.path.basename(args[0]) if args else '?'}  iters {args[1] if len(args) > 1 else '?'}")
    print(f"  queue   : {queue_of(pid) or '-'}")
    if run:
        r = parse_runlog(run)
        print(f"  run dir : {run}")
        if r.get("train_done"): print(f"  training finished: {r['train_done']}  (last iter {r.get('it','?')}/{r.get('it_end','?')}, reward {r.get('reward','?')}, ep_len {r.get('eplen','?')})")
        for s in r.get("surv", []): print(f"  eval    : [{s[0]}] push x{s[1]} survival={s[2]} body_err={s[3]}")
        if r.get("last_step"): print(f"  last step: {r['last_step']}")
        print(f"  log     : {r['log']} (updated {r['mtime']})")
print()

# ------------------------------------------------------------------ section 3: queues
def queue_jobs(script, argv, logtext):
    """(label, status) list. Best-effort: labels from `run_job X` / `job X` lines, or from
    label:rate:jerk args (smooth queue); status from start/end/done/skip lines in the log."""
    src = read(script)
    labels = [m.group(2) for m in re.finditer(r"^\s*(run_job|job)\s+(\S+)", src, re.M)
              if m.group(2) not in ("{", "()")]
    if not labels:
        i = argv.index(script) if script in argv else 0
        labels = [a.split(":")[0] for a in argv[i + 1:] if ":" in a]
    res = []
    for lab in labels:
        e = re.escape(lab)
        b = r"(?=[\s(]|$)"
        if re.search(rf"skip {e}{b}", logtext, re.M): st = "done (skipped: exists)"
        elif re.search(rf"\b(end|done) {e}{b}", logtext, re.M):
            m = re.findall(rf"\b(?:end|done) {e}{b}.*", logtext, re.M); st = "done  " + m[-1][len(lab) + 4:].strip()[:100]
        elif re.search(rf"\bstart {e}{b}", logtext, re.M): st = "RUNNING"
        elif re.search(rf"waiting for GPU \({e}\)", logtext): st = "WAITING for GPU"
        else: st = "pending"
        res.append((lab, st))
    return res

print("--- Queue scripts (job states are an estimate from the script + its log)")
running_scripts = set()
if not queues: print("none running")
for pid, (argv, script) in sorted(queues.items()):
    path = abspath(pid, script); running_scripts.add(path)
    log = fd1(pid)
    if not log or not os.path.isfile(log):
        log = script_log(path)
    lt = qlines(log) if log and os.path.isfile(log) else ""
    i = argv.index(script)
    print(f"[queue] pid {pid}  elapsed {etime(pid)}  {path}")
    print(f"  args : {' '.join(argv[i+1:]) or '-'}")
    print(f"  log  : {log or '?'}" + (f" (updated {ago(log)})" if lt else " (not readable)"))
    for lab, st in queue_jobs(path, argv, lt):
        print(f"    {lab:<24} {st}")
    last = [l for l in lt.splitlines() if l.startswith(("==", "skip", "!!", "   "))]
    last = [l for l in last if not l.startswith("== ") or re.match(r"=+ \d{4}-", l)] or last
    if last: print(f"  last queue line: {last[-1][:150]}")
print()

print("--- Known queue scripts not running")
known = sorted(set(glob.glob(f"{HOME}/src/G1_choreo_balance-*/runs/queue_1211*.sh") +
                   glob.glob(f"{HOME}/src/G1_choreo_balance-*/runs/*_1211/queue.sh")))
idle = [k for k in known if os.path.realpath(k) not in {os.path.realpath(r) for r in running_scripts}]
if not idle: print("none")
for k in idle:
    log = script_log(k)
    if not (log and os.path.isfile(log)):
        c = sorted(glob.glob(os.path.join(os.path.dirname(k), "queue*.log")), key=os.path.getmtime)
        log = c[-1] if c and os.path.dirname(k).endswith("_1211") else ""
    lt = qlines(log) if log else ""
    print(f"  {k}")
    print(f"      log: {log or 'not found'}" + (f" (updated {ago(log)})" if lt else ""))
    for lab, st in queue_jobs(k, [], lt):
        print(f"        {lab:<24} {st}")
    ls = [l for l in lt.splitlines() if l.startswith(("==", "skip"))]
    if ls: print(f"      last queue line: {ls[-1][:120]}")
PYEOF
