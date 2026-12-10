#!/usr/bin/env python3
"""preflight.py — one PASS/WARN/FAIL health check before training (NUBNIB laptop or AWS).

  python3 tools/preflight.py                       # laptop defaults (~/mujoco_playground/.venv)
  python3 tools/preflight.py --target aws --flavor cu12 --py <bundle>/venv/bin/python
  python3 tools/preflight.py --quick               # skip network + render (~5 s)
  python3 tools/preflight.py --json out.json       # machine-readable copy

Standard library only: it must run on a fresh host BEFORE any venv exists.
Exit code: 0 = no FAIL, 1 = at least one FAIL (WARN never fails).

GPU etiquette: if another process is already computing on the GPU (a night
queue), the checks that would open a CUDA context (torch/warp kernel test,
NVIDIA EGL render) are SKIPPED with a WARN, so running this never slows a
training job. --touch-gpu forces them anyway.

Sections: system, gpu, disk, network, python+versions (pinned vs installed),
imports, docker, mujoco render (egl / egl-mesa / osmesa), repo + offline assets.
Thresholds below are our own guesses, not organizer requirements.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HOME = Path.home()

# --- thresholds (guesses; tune here) -----------------------------------------
DISK_FAIL_GB, DISK_WARN_GB = 15, 40      # one run folder ~0.3-1 GB, bundle 0.7 GB, ckpts
RAM_WARN_GB = 16
DRIVER_MIN = {"cu13": 580, "cu12": 525, "laptop": 580}   # cloud/README.md
SM_MIN = 75                               # warp/torch wheels: compute capability >= 7.5
NET_HOSTS = ["github.com", "pypi.org", "files.pythonhosted.org"]

RESULTS: list[dict] = []
_COL = sys.stdout.isatty()


def report(status: str, name: str, detail: str = "", fix: str = "") -> None:
  RESULTS.append({"status": status, "check": name, "detail": detail, "fix": fix})
  c = {"PASS": "32", "WARN": "33", "FAIL": "31", "SKIP": "90"}[status]
  tag = f"\033[{c}m{status:4}\033[0m" if _COL else f"{status:4}"
  print(f"{tag}  {name:28} {detail}")
  if fix and status in ("FAIL", "WARN"):
    print(f"      -> {fix}")


def run(cmd: list[str] | str, timeout: float = 60, env: dict | None = None,
        shell: bool = False) -> tuple[int, str]:
  """(rc, stdout+stderr); rc=127 if the program is missing, 124 on timeout."""
  try:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       env={**os.environ, **(env or {})}, shell=shell)
    return p.returncode, (p.stdout + p.stderr).strip()
  except FileNotFoundError:
    return 127, "not found"
  except subprocess.TimeoutExpired:
    return 124, f"timeout after {timeout}s"


def section(title: str) -> None:
  print(f"\n== {title}")


# --- pure helpers (unit-tested in tools/test_preflight.py) --------------------


def parse_pins(text: str) -> dict[str, str]:
  """'name==1.2.3  # comment' lines -> {normalized name: version}. Other lines ignored."""
  pins = {}
  for line in text.splitlines():
    line = line.split("#", 1)[0].strip()
    m = re.match(r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?==([^\s;]+)", line)
    if m:
      pins[norm(m.group(1))] = m.group(2)
  return pins


def norm(name: str) -> str:
  return re.sub(r"[-_.]+", "-", name).lower()


def diff_pins(pins: dict[str, str], installed: dict[str, str]) -> tuple[list, list]:
  """-> (missing names, [(name, pinned, installed)] mismatches)."""
  missing = sorted(n for n in pins if n not in installed)
  wrong = sorted((n, pins[n], installed[n]) for n in pins
                 if n in installed and installed[n] != pins[n])
  return missing, wrong


def driver_major(v: str) -> int:
  m = re.match(r"(\d+)", v.strip())
  return int(m.group(1)) if m else -1


def free_gb(path: Path) -> float:
  p = path
  while not p.exists():
    p = p.parent
  return shutil.disk_usage(p).free / 1e9


# --- checks --------------------------------------------------------------------


def check_system() -> None:
  section("system")
  report("PASS", "os", f"{platform.platform()} python3 {platform.python_version()}")
  try:
    mem = dict(l.split(":", 1) for l in Path("/proc/meminfo").read_text().splitlines())
    tot = int(mem["MemTotal"].split()[0]) / 1e6; avail = int(mem["MemAvailable"].split()[0]) / 1e6
    report("PASS" if tot >= RAM_WARN_GB else "WARN", "ram", f"{avail:.0f} of {tot:.0f} GB available")
  except Exception as e:  # pylint: disable=broad-except
    report("WARN", "ram", f"unreadable: {e}")
  report("PASS", "cpu", f"{os.cpu_count()} logical cores")
  for tool, why in [("git", "repo"), ("bash", "pipeline"), ("flock", "auto-resume lock"),
                    ("tee", "pipeline log"), ("ffmpeg", "demo.mp4 (render falls back to npz)"),
                    ("uv", "bundle install / bh pip"), ("gh", "push + PRs (optional)")]:
    p = shutil.which(tool) or (str(HOME / ".local/bin" / tool) if (HOME / ".local/bin" / tool).exists() else None)
    hard = tool in ("git", "bash", "tee")
    report("PASS" if p else ("FAIL" if hard else "WARN"), f"bin.{tool}", p or f"missing ({why})")


def gpu_busy_pids() -> list[str]:
  rc, out = run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], 15)
  return [l.strip() for l in out.splitlines() if l.strip()] if rc == 0 else []


def check_gpu(flavor: str) -> dict:
  section("gpu")
  info = {"present": False, "busy": []}
  rc, out = run(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total,memory.used,"
                 "temperature.gpu,power.limit", "--format=csv,noheader,nounits"], 20)
  if rc != 0:
    report("FAIL", "gpu.nvidia-smi", out[:120], "install the NVIDIA driver / pick a GPU instance")
    return info
  name, drv, cc, mt, mu, temp, pl = [x.strip() for x in out.splitlines()[0].split(",")]
  info.update(present=True, name=name, driver=drv, cc=cc)
  report("PASS", "gpu.device", f"{name}, {mt} MiB, sm_{cc.replace('.', '')}, {temp} C, limit {pl} W")
  need = DRIVER_MIN.get(flavor, 525)
  report("PASS" if driver_major(drv) >= need else "FAIL", "gpu.driver",
         f"{drv} (need >= {need} for {flavor})",
         "cu12 flavour needs >=525; else update driver" if flavor == "cu13" else "update driver")
  try:
    ccv = int(float(cc) * 10)
  except ValueError:
    ccv = 0
  report("PASS" if ccv >= SM_MIN else "FAIL", "gpu.compute_cap", f"sm_{ccv} (need >= sm_{SM_MIN}; V100=sm_70 is out)")
  info["busy"] = gpu_busy_pids()
  if info["busy"]:
    report("WARN", "gpu.busy", f"{len(info['busy'])} process(es): " + "; ".join(info["busy"])[:160],
           "one GPU job at a time: wait for the queue, or accept +50% time")
  else:
    report("PASS", "gpu.busy", "idle (no compute processes)")
  return info


def check_disk() -> None:
  section("disk")
  for label, p in [("repo", REPO), ("home", HOME), ("tmp", Path(os.environ.get("TMPDIR", "/tmp")))]:
    gb = free_gb(p)
    st = "FAIL" if gb < DISK_FAIL_GB else "WARN" if gb < DISK_WARN_GB else "PASS"
    report(st, f"disk.{label}", f"{gb:.0f} GB free at {p}", "delete old runs/*/train/model_*.pt except the last")


def check_network() -> None:
  section("network (offline is allowed: pipeline verified offline 10 Dec)")
  for h in NET_HOSTS:
    t0 = time.time()
    try:
      socket.create_connection((h, 443), timeout=5).close()
      report("PASS", f"net.{h}", f"tcp/443 {1000 * (time.time() - t0):.0f} ms")
    except OSError as e:
      report("WARN", f"net.{h}", f"unreachable ({e.__class__.__name__})",
             "fine for training; needed only for pip/git/push")


PROBE = r"""
import json, sys
from importlib import metadata
out = {"python": sys.version.split()[0], "dists": {}, "imports": {}}
for d in metadata.distributions():
    n = d.metadata["Name"]
    if n: out["dists"][n] = d.version
for m in sys.argv[1].split(","):
    if not m: continue
    try:
        __import__(m); out["imports"][m] = "ok"
    except Exception as e:
        out["imports"][m] = f"{type(e).__name__}: {e}"[:200]
print("@@" + json.dumps(out))
"""


def probe_python(py: str, modules: list[str], cwd: Path, env: dict | None = None) -> dict | None:
  try:
    p = subprocess.run([py, "-c", PROBE, ",".join(modules)], capture_output=True, text=True,
                       timeout=180, cwd=str(cwd), env={**os.environ, **(env or {})})
  except (FileNotFoundError, subprocess.TimeoutExpired, PermissionError) as e:
    return {"error": str(e)}
  for line in p.stdout.splitlines():
    if line.startswith("@@"):
      return json.loads(line[2:])
  return {"error": (p.stderr or p.stdout)[-300:]}


def check_venv(label: str, py: str, lock: Path | None, modules: list[str], cwd: Path,
               env: dict | None = None, fail_on_mismatch: bool = False) -> None:
  section(f"{label} python: {py}")
  if not py or not Path(py).exists():
    report("FAIL", f"{label}.python", f"missing: {py}", "set --py / --tools-py, or run cloud/install.sh")
    return
  info = probe_python(py, modules, cwd, env)
  if not info or "error" in info:
    report("FAIL", f"{label}.python", f"probe failed: {(info or {}).get('error', '')}")
    return
  report("PASS", f"{label}.python", f"python {info['python']}, {len(info['dists'])} dists")
  installed = {norm(k): v for k, v in info["dists"].items()}
  if lock and lock.exists():
    missing, wrong = diff_pins(parse_pins(lock.read_text()), installed)
    # A local-version suffix (+cu130) on torch is the same pin for our purposes only if equal; report exact.
    st = "PASS" if not (missing or wrong) else ("FAIL" if fail_on_mismatch else "WARN")
    det = f"vs {lock.relative_to(REPO) if lock.is_relative_to(REPO) else lock}: {len(missing)} missing, {len(wrong)} differ"
    report(st, f"{label}.pins", det, "do NOT upgrade on event day; reinstall from the lock / bundle")
    for n, a, b in wrong[:12]:
      print(f"      {n}: pinned {a}, installed {b}")
    for n in missing[:12]:
      print(f"      {n}: pinned, not installed")
  elif lock:
    report("WARN", f"{label}.pins", f"lock file not found: {lock}")
  fix = (f"uv pip install --python {py} -r {lock}" if lock else "")
  for m, r in info["imports"].items():
    report("PASS" if r == "ok" else "FAIL", f"{label}.import.{m}", "" if r == "ok" else r, fix)


GPU_PROBE = r"""
import torch, warp as wp
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
cc = "sm_%d%d" % torch.cuda.get_device_capability()
archs = torch.cuda.get_arch_list()
x = torch.randn(512, 512, device="cuda"); float((x @ x).sum())
wp.init(); n = wp.get_cuda_device_count()
assert n > 0, "warp sees no CUDA device"
print(f"torch {torch.__version__} cuda {torch.version.cuda} {cc} native={cc in archs} | warp {wp.__version__} devices={n}")
"""


def check_cuda_stack(py: str, gpu: dict, touch: bool, cwd: Path) -> None:
  section("cuda stack (torch + warp kernels)")
  if not gpu.get("present"):
    report("SKIP", "cuda.kernels", "no GPU")
    return
  if gpu.get("busy") and not touch:
    report("WARN", "cuda.kernels", "SKIPPED: GPU busy (would open a CUDA context). --touch-gpu to force")
    return
  rc, out = run([py, "-c", GPU_PROBE], 240)
  ok = rc == 0
  report("PASS" if ok else "FAIL", "cuda.kernels", out.splitlines()[-1][:200] if out else f"rc={rc}",
         "torch wheel has no kernels for this GPU (sm_120 needs cu128+) or driver too old")
  if ok and "native=False" in out:
    report("WARN", "cuda.native_arch", "no native kernels: PTX JIT (slow first call, untested)")


RENDER_PROBE = r"""
import mujoco, numpy as np
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 3"/><geom type="sphere" size=".1" pos="0 0 .5"/><geom type="plane" size="1 1 .1"/></worldbody></mujoco>')
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 64, 64); r.update_scene(d); img = r.render()
assert img.shape == (64, 64, 3) and img.std() > 0, "blank frame"
print("frame ok", img.mean().round(1))
"""
MESA_EGL = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"


def check_render(py: str, gpu: dict, touch: bool, cwd: Path) -> None:
  section("mujoco offscreen render (demo.mp4, CPU tricks)")
  modes = []
  if gpu.get("present") and (touch or not gpu.get("busy")):
    modes.append(("egl", {"MUJOCO_GL": "egl"}))
  elif gpu.get("present"):
    report("SKIP", "render.egl(nvidia)", "GPU busy; --touch-gpu to test")
  if Path(MESA_EGL).exists():
    modes.append(("egl-mesa", {"MUJOCO_GL": "egl", "__EGL_VENDOR_LIBRARY_FILENAMES": MESA_EGL}))
  modes.append(("osmesa", {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}))
  ok_any = False
  for label, env in modes:
    rc, out = run([py, "-c", RENDER_PROBE], 90, env=env)
    ok_any |= rc == 0
    lines = out.splitlines()
    msg = next((l for l in lines if l.startswith("frame ok")), lines[-1] if lines else f"rc={rc}")
    report("PASS" if rc == 0 else "WARN", f"render.{label}", msg[:150],
           "apt install libegl1 libosmesa6 (render failure never stops training)")
  if not ok_any:
    report("FAIL", "render.any", "no offscreen backend works: no demo.mp4", "apt install libegl1-mesa libosmesa6")


def check_docker(flavor: str) -> None:
  section("docker (optional: install.sh falls back to a native venv)")
  if not shutil.which("docker"):
    report("WARN", "docker.bin", "not installed (native path will be used)")
    return
  rc, out = run(["docker", "info", "--format", "{{json .Runtimes}}"], 20)
  if rc != 0:
    report("WARN", "docker.daemon", out[:150], "user not in docker group? sudo usermod -aG docker $USER")
    return
  report("PASS", "docker.daemon", "reachable")
  report("PASS" if '"nvidia"' in out else "WARN", "docker.nvidia_runtime",
         "nvidia runtime registered" if '"nvidia"' in out else "no nvidia runtime (nvidia-container-toolkit)")
  rc, imgs = run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"], 20)
  want = f"bearhuss:{flavor if flavor in ('cu12', 'cu13') else 'cu13'}"
  report("PASS" if want in imgs.split() else "WARN", "docker.image", want + (" present" if want in imgs.split() else " not built (install.sh builds it)"))


def check_repo(mjp_dir: Path, target: str) -> None:
  section("repo + offline assets")
  rc, br = run(["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"], 10)
  _, sha = run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], 10)
  _, dirty = run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"], 10)
  report("PASS" if rc == 0 else "WARN", "repo.branch",
         (f"{br}@{sha}" + (" (uncommitted changes)" if dirty else "")) if rc == 0 else "not a git checkout (bundle copy?)")
  rc, mb = run(["git", "-C", str(mjp_dir), "rev-parse", "--abbrev-ref", "HEAD"], 10)
  _, msha = run(["git", "-C", str(mjp_dir), "rev-parse", "HEAD"], 10)
  lock = (REPO / "env_lock/playground_commit.txt")
  want = lock.read_text().split()[0] if lock.exists() else ""
  st = "PASS" if rc == 0 else "FAIL"
  det = f"{mjp_dir} {mb}@{msha[:7]}"
  if rc == 0 and want and not msha.startswith(want):
    det += f" (env_lock says {want[:7]}; ok if you chose ness-g23/ness-obsspec on purpose)"
  report(st, "playground.checkout", det, "MJP_DIR wrong?")
  local = Path(os.environ.get("MUJOCO_PLAYGROUND_LOCAL_DIR", mjp_dir / ".local"))
  menag = local / "github.com_google-deepmind_mujoco_menagerie"
  report("PASS" if menag.exists() else "WARN", "playground.menagerie_cache",
         str(local) + ("" if menag.exists() else " has no menagerie: first run git-clones it (needs network)"))
  for f in ["pipeline/new_clip.sh", "tools/validate_onnx.py", "tools/safety_check.py", "robots/obs_spec.py"]:
    report("PASS" if (REPO / f).exists() else "FAIL", f"repo.file.{Path(f).name}", "" if (REPO / f).exists() else "missing")
  if target == "aws" and os.environ.get("BH_PREFIX"):
    ck = Path(os.environ["BH_PREFIX"]) / "ckpt"
    report("PASS" if ck.exists() else "WARN", "bundle.ckpt", str(ck))


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--target", choices=["laptop", "aws"], default="laptop")
  ap.add_argument("--flavor", choices=["laptop", "cu12", "cu13"], default=None,
                  help="which lock to compare against (default: laptop, or cu13 on aws)")
  ap.add_argument("--mjp_dir", default=os.environ.get("MJP_DIR", str(HOME / "mujoco_playground")))
  ap.add_argument("--py", default=os.environ.get("PY"), help="Playground venv python")
  ap.add_argument("--tools_py", default=os.environ.get("TOOLS_PY"), help="python with onnx/onnxruntime")
  ap.add_argument("--quick", action="store_true", help="skip network, render, docker")
  ap.add_argument("--touch_gpu", "--touch-gpu", action="store_true", help="run CUDA/EGL probes even if the GPU is busy")
  ap.add_argument("--strict_pins", action="store_true", help="pin mismatch = FAIL instead of WARN")
  ap.add_argument("--json", help="write results here")
  a = ap.parse_args()
  flavor = a.flavor or ("cu13" if a.target == "aws" else "laptop")
  mjp = Path(a.mjp_dir).expanduser()
  py = a.py or str(mjp / ".venv/bin/python")
  tools_py = a.tools_py or next((str(p) for p in [REPO / ".venv-tools/bin/python",
                                                  HOME / "src/G1_choreo_balance/.venv-tools/bin/python"]
                                 if p.exists()), "")
  lock = {"laptop": REPO / "env_lock/playground_requirements.txt",
          "cu12": REPO / "cloud/requirements/lock-cu12.txt",
          "cu13": REPO / "cloud/requirements/lock-cu13.txt"}[flavor]
  print(f"preflight {time.strftime('%F %T')} target={a.target} flavor={flavor} repo={REPO}")

  check_system()
  gpu = check_gpu(flavor)
  check_disk()
  if not a.quick:
    check_network()
  check_venv("playground", py, lock,
             ["numpy", "mujoco", "mujoco_warp", "warp", "torch", "rsl_rl", "mujoco_playground",
              "robots.robot_config", "pipeline.dr"],
             REPO, env={"PYTHONPATH": f"{REPO}:{REPO / 'pipeline'}:{mjp}"}, fail_on_mismatch=a.strict_pins)
  check_venv("tools", tools_py, REPO / "tools/requirements-tools.txt",
             ["numpy", "yaml", "onnx", "onnxruntime", "mujoco"], REPO, fail_on_mismatch=a.strict_pins)
  check_cuda_stack(py, gpu, a.touch_gpu, REPO)
  if not a.quick:
    check_render(py, gpu, a.touch_gpu, REPO)
    check_docker(flavor)
  check_repo(mjp, a.target)

  n = {s: sum(r["status"] == s for r in RESULTS) for s in ("PASS", "WARN", "FAIL", "SKIP")}
  verdict = "FAIL" if n["FAIL"] else "PASS"
  print(f"\n== PREFLIGHT {verdict}: {n['PASS']} pass, {n['WARN']} warn, {n['FAIL']} fail, {n['SKIP']} skip")
  for r in RESULTS:
    if r["status"] == "FAIL":
      print(f"   FAIL {r['check']}: {r['detail']}")
  if a.json:
    Path(a.json).write_text(json.dumps({"verdict": verdict, "counts": n, "target": a.target,
                                        "flavor": flavor, "results": RESULTS}, indent=2))
  return 1 if n["FAIL"] else 0


if __name__ == "__main__":
  sys.exit(main())
