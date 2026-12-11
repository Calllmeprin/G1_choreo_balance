# Training speed & machine tuning notes (NUBNIB, RTX 5070 Ti Laptop 12 GB)

Measured 10-11 Dec 2026. Defaults are **unchanged**: `NWORLD=4096`, fp32, fans 60%.

## 1. Where the time goes
- GPU is **power-bound**, not idle: ~97-100 W of a 100 W Dynamic Boost limit (max 115 W,
  default 70 W). `sudo nvidia-smi -pl 115` -> "not supported" on this laptop GPU.
- `gpu_util` 75-92% is not 25% free capacity: the gaps are the single-threaded Python
  PPO loop (one CPU core ~100%). VRAM 1.7-2 GB is on-demand allocation, not spare compute.
- Two GPU jobs at once is a loss: a 16-world eval next to training took 0.88 -> 1.35 s/iter (+50%).
  CPU-only work (render, export, retarget) in parallel is free.
- Dynamic Boost lowers the GPU limit to ~85 W during CPU-heavy phases (eval/render) and
  recovers by itself within ~2-3 min.

## 2. Cooling
- The hot part is the **CPU** (single busy core at 5+ GHz turbo -> package spikes to 105 C
  during compile/eval), not the GPU (71-75 C).
- Fan sweep during a 3000-iter R1 run, 4 min per level (`runs/fan_sweep.sh`):

  | fan % | RPM | CPU avg/max | CPU throttle | GPU C | s/iter |
  |---|---|---|---|---|---|
  | 100 | 6760 | 84/94 | 9 ms/min | 71.5 | 0.792 |
  | 80 | 6400 | 82/96 | 0 | 72.3 | 0.813 |
  | 70 | 6210 | 82/92 | 0 | 73.1 | 0.802 |
  | 60 | 6020 | 86/94 | 0 | 73.6 | 0.789 |
  | 50 | 5860 | 86/95 | 0 | 74.2 | 0.792 |

  No speed difference; **60%** chosen (one step of margin). Ness's user is in group
  `linuwu_sense`, so no sudo needed:
  `echo 60,60 > /sys/devices/platform/acer-wmi/predator_sense/fan_speed` (`0,0` = auto).

## 3. Batch size (nworld) A/B — quality, not just speed
dance2 0-20 s on G1-29, warm start from `dance20s_w1/model_2999.pt`, same samples:

| config | seed | train s | surv 0x/1x/2x | body err 1x |
|---|---|---|---|---|
| 4096 x 1000 | 0 | 906 | 1.000/1.000/**0.875** | 0.034 |
| 8192 x 500 | 0 | 720 | 1.000/0.984/**0.781** | 0.042 |
| 4096 x 1000 | 1 | 899 | 1.000/1.000/**0.984** | 0.033 |
| 8192 x 500 | 1 | 726 | 1.000/1.000/**0.844** | 0.041 |

8192 is ~20% faster but clearly less robust on both seeds -> **keep NWORLD=4096**.

## 4. Throughput speed test (steps/s only, NOT policy quality)
walk1 on G1-23, 40 iterations per config, GPU otherwise idle (run by another session):

| config | steps/s | vs baseline |
|---|---|---|
| 4096 fp32 (current) | 130,670 | — |
| 4096 bf16 | 145,104 | +11% |
| 4096 `torch.compile` (default) | 130,631 | 0% |
| 8192 fp32 | 151,766 | +16% |
| 8192 bf16 | 176,865 | +35% |
| 16384 fp32 | 167,937 | +29% |
| **16384 bf16** | **197,294** | **+51%** |
| 16384 bf16 + compile | 189,575 | +45% |

- bf16 speeds up the PPO update (~0.15 -> 0.095 s/iter) without changing hyperparameters.
- `torch.compile` gives nothing; `reduce-overhead` mode does not work with rsl_rl.
- Larger nworld changes the PPO batch (see section 3): faster steps, possibly worse policy.
- `BF16=1` is being added to `new_clip.sh` as **opt-in, default off** (PR #14).

## 5. Next test — decides whether to use BF16=1 (WAITING for Ness's go-ahead; do not start automatically)
One pair, same clip / seed / iters, only bf16 differs:
```bash
# A: baseline
NWORLD=4096 pipeline/new_clip.sh <clip.csv> 1000 <warm.pt>
# B: bf16 (needs PR #14)
NWORLD=4096 BF16=1 pipeline/new_clip.sh <clip.csv> 1000 <warm.pt>
```
Compare `train_s`, survival 0x/1x/2x and body/torso error (`runs/timing_log.csv`,
`eval/results.csv`). Adopt BF16=1 only if 2x survival does not drop (> ~0.03) and body
error is not worse; otherwise stay fp32. Ideally repeat with seed 1 (one seed flipped
0.875 vs 0.984 in section 3).

## Tools
- `tools/usage_monitor.py` — live view / CSV / `--summary`; `new_clip.sh` logs
  `RUN/usage.csv` + `usage_summary.json` by default (`MONITOR=0` to disable).

## 6. BF16 A/B result (11 Dec 07:53-09:10) — **do NOT use BF16=1**
G1-23 dance1, warm start from model_2999, 1000 it, 4096 envs, push x1.5, no DR
(PR #14 branch `ness/day15-prep` @ 8b8edee), interleaved A0 B0 A1 B1:

| run | seed | train s | surv 0x/1x/2x | body / torso err |
|---|---|---|---|---|
| fp32 | 0 | 927 | 1.000/1.000/1.000 | 0.028 / 0.077 |
| **bf16** | 0 | 802 | **0.000/0.000/0.000** | nan |
| fp32 | 1 | 915 | 1.000/1.000/1.000 | 0.029 / 0.076 |
| **bf16** | 1 | (stopped at it 3908/3999) | — | — |

bf16 is 13% faster but **diverges at once**: the critic's value loss jumps 0.6 -> 2.5e9 at the
2nd iteration (mean reward 1.6 -> -470 -> -1307), on both seeds. The resulting policy falls
immediately and outputs NaN in eval. The +11% speed test was 40 iterations and never checked
quality. Keep fp32 (BF16 default off). Not tested: bf16 from scratch.

Retry from **scratch** (11 Dec 09:48, same setup, no warm start): bf16 value loss
1.2 -> 12.9 -> 15.7 -> **1.18e6** at iteration 3, reward -2 -> -320, vs fp32 scratch
(dance1_first20s_1210_1739) 0.94 -> 0.08 and reward ~-1 over the same iterations.
Stopped after ~25 iterations. So bf16 is broken for this task in both warm start and
scratch, not a warm-start artefact. Likely cause: `train.py` wraps the WHOLE PPO update
(value targets/returns, losses) in bf16 autocast; fixing it means changing the Playground
trainer, which the pre-event rule forbids.
