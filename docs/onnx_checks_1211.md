# ONNX deliverable checks, 11 Dec 2026 (CPU)

Tools: `tools/onnx_compliance.py` (c), `tools/onnx_latency.py` (e), `tools/test_onnx_edge_cases.py` (f), plus `tools/make_old_ort_envs.sh` and `tools/onnx_ort_runner.py`.

## (c) Compliance: one real problem found, and a fix

| policy | I/O | ops | opset / IR | onnxruntime 1.14.1 | onnxruntime 1.16.3 | after `--write_compat --min_ort 1.14` |
|---|---|---|---|---|---|---|
| G1-23 dance1 (ready 1210_1739) | obs [1,130] -> actions [1,23] | Gemm, Elu, Sub, Div | 18 / **10** | **FAIL to load** | **FAIL to load** | opset 18 / IR 8: loads on 1.14.1 and 1.16.3, max diff 3.6e-7 |
| R1 dance1 (monitor 1210_1932) | obs [1,135] -> actions [1,24] | same | 18 / **10** | **FAIL** | **FAIL** | PASS, 4.8e-7 |
| R1 as r1_26 (adapted) | obs [1,145] -> actions [1,26] | + Gather, MatMul | 18 / **10** | **FAIL** | **FAIL** | PASS, 4.8e-7 |

Our torch exports write IR version 10, so they need **onnxruntime >= 1.18**. If the organizers' runtime is older, the file will not even load.
`--write_compat OUT --min_ort 1.14` lowers the IR (and the opset if needed) and re-runs every check on the copy. The copy's output is bit-identical in onnxruntime 1.32. Everything else passes: a single file, no external data, the full checker, strict shape inference, only ai.onnx ops, float32, fixed batch 1, and finite, deterministic output.
**Recommendation:** ship the compat copy, or ask the organizers on 15 Dec which onnxruntime they run. The exporter was **not** changed. That would be a follow-up (an opt-in flag in `pipeline/export_policy.py`).

## (e) CPU latency (NUBNIB, GPU training running in parallel, load ~6)


### G1-23 dance1

| threads | exec | opt | spin | p50 | p90 | p99 | p99.9 | max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | seq | all | False | 0.0212 | 0.0238 | 0.0567 | 0.5269 | 1.965 |
| 1 | seq | basic | False | 0.0215 | 0.0219 | 0.0261 | 0.0956 | 0.138 |
| 1 | par | all | False | 0.0207 | 0.0210 | 0.0245 | 0.0904 | 0.140 |
| 1 | par | basic | False | 0.0210 | 0.0213 | 0.0266 | 0.0992 | 0.558 |
| 2 | seq | all | False | 0.0224 | 0.0243 | 0.0322 | 0.1177 | 3.495 |
| 2 | seq | all | True | 0.0198 | 0.0212 | 0.0265 | 0.0938 | 0.107 |
| 2 | seq | basic | False | 0.0230 | 0.0245 | 0.0288 | 0.0997 | 0.461 |
| 2 | seq | basic | True | 0.0203 | 0.0215 | 0.0256 | 0.0957 | 0.276 |
| 2 | par | all | False | 0.0225 | 0.0242 | 0.0296 | 0.1023 | 0.593 |
| 2 | par | all | True | 0.0198 | 0.0210 | 0.0238 | 0.0362 | 0.071 |
| 2 | par | basic | False | 0.0228 | 0.0244 | 0.0278 | 0.0486 | 0.103 |
| 2 | par | basic | True | 0.0205 | 0.0217 | 0.0245 | 0.0409 | 0.065 |
| 4 | seq | all | False | 0.0222 | 0.0244 | 0.0280 | 0.1021 | 0.525 |
| 4 | seq | all | True | 0.0194 | 0.0230 | 0.0301 | 0.4346 | 1.328 |
| 4 | seq | basic | False | 0.0260 | 0.0281 | 0.0372 | 0.4590 | 1.633 |
| 4 | seq | basic | True | 0.0189 | 0.0220 | 0.0323 | 0.3415 | 1.091 |
| 4 | par | all | False | 0.0237 | 0.0257 | 0.0294 | 0.0588 | 0.532 |
| 4 | par | all | True | 0.0185 | 0.0227 | 0.0328 | 0.3486 | 2.918 |
| 4 | par | basic | False | 0.0238 | 0.0257 | 0.0294 | 0.0502 | 0.105 |
| 4 | par | basic | True | 0.0189 | 0.0218 | 0.0306 | 0.3729 | 0.679 |

Paced 50 Hz, 10 s, threads=1 spin=False: 0/500 missed deadlines, worst wake-up 4.78 ms late.

Paced 50 Hz, 10 s, threads=2 spin=True: 0/500 missed deadlines, worst wake-up 3.37 ms late.

### R1 as r1_26

| threads | exec | opt | spin | p50 | p90 | p99 | p99.9 | max (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | seq | all | False | 0.0210 | 0.0214 | 0.0376 | 0.2533 | 0.348 |
| 1 | seq | basic | False | 0.0217 | 0.0221 | 0.0262 | 0.1267 | 0.336 |
| 1 | par | all | False | 0.0212 | 0.0215 | 0.0236 | 0.0380 | 0.075 |
| 1 | par | basic | False | 0.0217 | 0.0220 | 0.0241 | 0.0397 | 0.051 |
| 2 | seq | all | False | 0.0230 | 0.0247 | 0.0280 | 0.0410 | 0.085 |
| 2 | seq | all | True | 0.0215 | 0.0235 | 0.0467 | 0.3971 | 2.059 |
| 2 | seq | basic | False | 0.0243 | 0.0262 | 0.0468 | 0.2997 | 1.618 |
| 2 | seq | basic | True | 0.0217 | 0.0233 | 0.0272 | 0.0619 | 3.673 |
| 2 | par | all | False | 0.0242 | 0.0261 | 0.0295 | 0.0447 | 0.075 |
| 2 | par | all | True | 0.0213 | 0.0229 | 0.0267 | 0.0503 | 0.100 |
| 2 | par | basic | False | 0.0244 | 0.0262 | 0.0297 | 0.0480 | 0.114 |
| 2 | par | basic | True | 0.0224 | 0.0247 | 0.0292 | 0.1442 | 1.771 |
| 4 | seq | all | False | 0.0249 | 0.0268 | 0.0309 | 0.0514 | 0.252 |
| 4 | seq | all | True | 0.0199 | 0.0241 | 0.0322 | 0.4086 | 3.026 |
| 4 | seq | basic | False | 0.0251 | 0.0270 | 0.0316 | 0.0711 | 0.642 |
| 4 | seq | basic | True | 0.0202 | 0.0216 | 0.0260 | 0.1905 | 3.859 |
| 4 | par | all | False | 0.0246 | 0.0267 | 0.0318 | 0.0451 | 0.077 |
| 4 | par | all | True | 0.0195 | 0.0225 | 0.0302 | 0.2394 | 0.731 |
| 4 | par | basic | False | 0.0250 | 0.0270 | 0.0318 | 0.0742 | 1.743 |
| 4 | par | basic | True | 0.0202 | 0.0241 | 0.0289 | 0.2432 | 2.147 |

Paced 50 Hz, 10 s, threads=1 spin=False: 0/500 missed deadlines, worst wake-up 3.77 ms late.

Paced 50 Hz, 10 s, threads=1 spin=False: 0/500 missed deadlines, worst wake-up 3.63 ms late.

Environment: onnxruntime 1.32.0, 24 logical CPUs, 10,000 timed calls per row.

Conclusion: one forward pass takes about **0.02 ms at p50 and 0.03 ms at p99**, roughly 0.15 % of the 20 ms budget, so the thread setting does not matter.
Recommendation: **1 intra-op thread, sequential, spinning off**. More threads and spinning raise p99.9 and max (up to 3 to 4 ms spikes) and burn a core.
The real-time risk is the OS sleep jitter, not the network: a paced loop woke up as much as 4.8 ms late, with 0 missed deadlines.
The `extra_timing.yaml` scenarios in PR #10 show the policies tolerate ±10 ms jitter in sim.

## (f) Adapter edge cases (`pytest tools/test_onnx_edge_cases.py`: 12 tests)

These pass, checked against an independent numpy model of the kit:
- r1_26 with 26 actions, shuffled joints and absolute targets.
- The chain of a 24-joint R1 policy, then `adapt_onnx_joints` (r1_26), then the kit adapter. The head actions are exactly 0 and the head observations are ignored.
- A 26-joint kit on a 24-joint network is refused.
- Term-major history with a different history per term, in both age orders.
- Frame-major, newest-first history with an xyzw quaternion on r1_26.
- term_major vs frame_major vectors are not interchangeable (a wrong value in the kit file scrambles the input).
- xyzw and wxyz quaternions.
- Dynamic batch 5 gives the same result as row by row.
- An adapted file goes through the compliance check, including `--write_compat`.

**Known gap (documented in a test, not fixed):** the env feeds `base_quat` with w >= 0, but the adapter does not canonicalize the sign. If a kit sends -q (the same rotation), the policy receives an input it never saw in training. Add `q*sign(w)` in the adapter if the kit uses a quaternion term and does not promise w >= 0.

