# One policy for many clips: feasibility, design, cost (NOT trained)

Status 2026-12-11: CPU prep only. Dataset builder `tools/multiclip/build_dataset.py`
works and an example set converts to a G1-23 `ref.npz` (360 s, 18 004 frames,
5 s on CPU). No GPU run has been made: everything about training below is an
estimate, marked as such.

## Why it is feasible without changing the env

`G1WholeBodyTracking` (Playground) is a **reference-conditioned tracker**. The
actor sees, every step, the reference joint positions + velocities (`command`),
the reference torso pose in the robot frame (`motion_anchor_*`) and its own
state. It never sees a clip id, a phase or the time index. So "a policy for
clip X" is really "a tracker that has only practised clip X".

The env loads ONE npz and, at every reset, samples a start time with adaptive
failure bins (1 s bins over the whole file, more samples where episodes fail);
an episode is 10 s or until the motion ends. If that one npz contains N clips
back to back, the same code trains one tracker on all of them, and the
adaptive sampler already spends more time on the hard seconds of every clip.

Evidence that long, varied references are learnable in our budget: dance2
(225 s) and walk2 (238 s), scratch, 3000 it x 4096 envs, reached survival
1.00 / 1.00 / 0.98-1.00 at push 0 / 1 / 2x on G1-23 and R1 (night queue
2026-12-10, `queue_1210_night_results.csv`). A 225 s LAFAN take already mixes
many moves.

## Options

| | A. Concatenate (built) | B. Multi-motion loader (design only) |
|---|---|---|
| env change | none | `motion_loader.py` + `motion_command.py` in the Playground |
| what | `build_dataset.py`: N clips -> one CSV/npz, stance (or matched Hermite blend) between clips, seams sidecar, index | list of npz, per-env clip id, per-clip bins, episode never crosses a clip end |
| clip weights | integer repeat (`weight: 3`) | probability per clip, mixed into the adaptive bins |
| boundary handling | real transitions (stance or blend): an episode crossing a boundary practises "finish, stand, start next" | none needed |
| ONNX / obs | unchanged (same 1 x 160 / kit layout) | unchanged |
| risk | stance segments ~7 % of time; repeated short clips use memory | Playground patch the day before the event |

Recommendation: **A**. It is already usable with `pipeline/new_clip.sh`, keeps
the exported policy interface identical, and the boundary transitions are
themselves useful practice for routines. B only pays off with dozens of clips.

### B, if we ever need it (sketch)

- `MotionLoader` takes a list; concatenates tensors and keeps `clip_start[k]`,
  `clip_len[k]`.
- `MotionCommand`: `time_steps` stays global; a new `clip_end[env]`; the
  motion-end termination becomes `time_steps >= clip_end[env]`.
- bins: same global 1 s bins, but a bin is never sampled within 10 s of its
  clip's end unless the clip is shorter; prior `p0[bin] = w[clip] / len[clip]`
  multiplied into the adaptive probabilities.
- No observation change, so the exporter, obs spec adapter and safety gate
  need nothing.

## Dataset recipe (A)

```bash
python tools/multiclip/build_dataset.py tools/multiclip/example_dataset.yaml \
    --out ~/clips/multiclip/set_a.csv --robot g1_23
# -> set_a.csv, set_a.seams.json (16 seams), set_a.index.json (ranges, shares,
#    clean flags, lint, cost estimate)
```

Example set (`example_dataset.yaml`): dance1 0-100 s, dance2 0-27 and 34-92 s,
walk1 0-60 s, walk2 0-60 s, Pexels GMR dance x3; slices skip the known
tilt/low-root spots; motion_clean `smooth,speed,limits` per clip.
Result: 360 s, stance + blend share 7 %, lint only `fast_root_spin` (dance1
72-84 s spins, real content). `join: matched` gives 338 s and 9 seams instead.

## Cost (ESTIMATE, laptop RTX 5070 Ti, 4096 envs)

Rule: give every second of motion the experience the 225-238 s single-clip
runs needed (low), or 2x that (high, assumption: mixing styles is harder).
Warm start counted as half (assumption from the dance2 warm A/B).

| set | robot | scratch | warm (from a dance1 ckpt) |
|---|---|---|---|
| 360 s (example) | G1-23 | 5 000-10 000 it, 1.3-2.6 h | 2 500-5 000 it, 0.7-1.3 h |
| 360 s (example) | R1 | 5 000-10 000 it, 1.2-2.3 h | 2 500-5 000 it, 0.6-1.2 h |
| 600 s | G1-23 | 8 000-16 000 it, 2.1-4.2 h | 4 000-8 000 it, 1.0-2.1 h |

Notes:
- Do not trade iterations for envs: the 8192 x 500 vs 4096 x 1000 A/B (same
  samples) was worse at 2x push (0.78 / 0.84 vs 0.88 / 0.98 survival).
- s/iter used: G1-23 0.94, R1 0.84 (night queue). Cloud GPUs: unmeasured.
- Network is 512-256-128 MLP (actor and critic). If the high end is not
  enough, capacity is the first suspect (not tested).

## How to judge it (when a GPU slot exists)

1. Train A on the example set, G1-23, warm from
   `ready/runs/dance1_first20s_1210_1739` model_2999, 5 000 it, DR as the
   current best (`DR=robust,smooth,lpf,cliptargets` if the tail queue picks it).
2. `pipeline/new_clip.sh` eval + seam metrics run by themselves (seams sidecar).
3. Test-motion set with the ONE onnx:
   `tools/testset/run_testset.py --onnx <multi>/export/policy.onnx ...`
   Pass bar: every case the single-clip policies pass, plus `switch_fast_*`
   (the dance1-only policy falls there at 6.9-9.8 s, 2026-12-11 CPU run).
4. Compare per-clip tracking error to the single-clip policies (benchmark on
   each clip's own npz). Accept a small loss for one policy that does all.

## Untested / open

- No multi-clip training run exists. Iteration numbers are extrapolations.
- `weight:` repeats a clip, which also repeats its stance transitions.
- R1 native CSVs (root scale) were not used here; the set is G1-29 CSVs mapped
  by joint name.
