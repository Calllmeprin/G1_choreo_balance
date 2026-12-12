# Estimator / timing / Prince-profile results, 11 Dec 2026 (CPU, untuned thresholds)

Policies: G1-23 `ready/runs/dance1_first20s_1210_1739` and R1 `monitor/runs/dance1_first20s_1210_1932` (3000 it, push x1.5), dance1 20 s clip, training MJCF. Worst over seeds. torso = torso position error vs reference (m), rate = max target jump (rad/step), margin = joint-limit margin (rad, <0 = past the stop).

## State estimator + obs noise (extra_estimator.yaml)

| scenario | G1-23 surv | G1-23 torso mean/max | G1-23 rate | R1 surv | R1 torso mean/max | R1 rate |
|---|---|---|---|---|---|---|
| nominal | 1/1 | 0.037 / 0.116 | 0.47 | 1/1 | 0.044 / 0.121 | 0.38 |
| obs_noise | 3/3 | 0.049 / 0.131 | 1.33 | 3/3 | 0.054 / 0.128 | 0.54 |
| se_linvel_bias_0p1 | 3/3 | 0.067 / 0.182 | 0.48 | 3/3 | 0.066 / 0.166 | 0.38 |
| se_linvel_bias_0p3 | 3/3 | 0.182 / 0.374 | 0.49 | 3/3 | 0.232 / 0.552 | 0.87 |
| se_linvel_drift_0p1 | 3/3 | 0.185 / 0.332 | 0.48 | 3/3 | 0.276 / 0.487 | 0.69 |
| se_linvel_scale_1p3 | 1/1 | 0.061 / 0.166 | 0.48 | 1/1 | 0.075 / 0.188 | 0.39 |
| se_linvel_scale_0p7 | 1/1 | 0.053 / 0.178 | 0.48 | 1/1 | 0.054 / 0.154 | 0.38 |
| se_linvel_delay_2 | 1/1 | 0.043 / 0.129 | 0.45 | 1/1 | 0.044 / 0.128 | 0.38 |
| se_linvel_zero | 1/1 | 0.207 / 0.769 | 1.82 | 1/1 | 0.215 / 0.694 | 1.14 |
| se_anchor_bias_0p05 | 3/3 | 0.075 / 0.181 | 0.48 | 3/3 | 0.084 / 0.197 | 0.38 |
| se_anchor_bias_0p15 | 3/3 | 0.183 / 0.314 | 0.48 | 3/3 | 0.221 / 0.331 | 0.93 |
| se_anchor_drift_0p05 | 3/3 | 0.220 / 0.412 | 0.47 | 3/3 | 0.201 / 0.371 | 0.41 |
| se_anchor_ori_bias | 3/3 | 0.115 / 0.281 | 0.50 | 3/3 | 0.165 / 0.526 | 0.90 |
| se_gyro_bias_0p05 | 3/3 | 0.046 / 0.138 | 0.48 | 3/3 | 0.056 / 0.157 | 0.38 |
| obs_noise_2x | 3/3 | 0.068 / 0.197 | 1.49 | 3/3 | 0.091 / 0.211 | 0.90 |
| obs_noise_gauss_1x | 3/3 | 0.084 / 0.236 | 1.51 | 3/3 | 0.080 / 0.255 | 1.27 |
| se_combined | 3/3 | 0.093 / 0.232 | 0.77 | 3/3 | 0.141 / 0.350 | 0.70 |

## Control timing (extra_timing.yaml)

| scenario | G1-23 surv | G1-23 torso mean/max | G1-23 rate | R1 surv | R1 torso mean/max | R1 rate |
|---|---|---|---|---|---|---|
| nominal | 1/1 | 0.037 / 0.116 | 0.47 | 1/1 | 0.044 / 0.121 | 0.38 |
| sim_1ms_nominal | 1/1 | 0.037 / 0.112 | 0.47 | 1/1 | 0.045 / 0.119 | 0.39 |
| rate_40hz | 1/1 | 0.040 / 0.134 | 0.51 | 1/1 | 0.042 / 0.131 | 0.46 |
| rate_45hz | 1/1 | 0.038 / 0.126 | 0.49 | 1/1 | 0.047 / 0.127 | 0.39 |
| rate_55hz | 1/1 | 0.038 / 0.115 | 0.46 | 1/1 | 0.047 / 0.119 | 0.38 |
| rate_60hz | 1/1 | 0.039 / 0.108 | 0.45 | 1/1 | 0.048 / 0.114 | 0.38 |
| jitter_2ms | 3/3 | 0.037 / 0.114 | 0.49 | 3/3 | 0.046 / 0.121 | 0.39 |
| jitter_5ms | 3/3 | 0.038 / 0.118 | 0.50 | 3/3 | 0.046 / 0.122 | 0.40 |
| drop_5pct | 3/3 | 0.038 / 0.124 | 0.52 | 3/3 | 0.045 / 0.122 | 0.40 |
| drop_20pct | 3/3 | 0.045 / 0.124 | 0.69 | 3/3 | 0.057 / 0.187 | 0.53 |
| timing_combined | 3/3 | 0.045 / 0.157 | 0.50 | 3/3 | 0.042 / 0.146 | 0.52 |

## Breaking points (ad-hoc, not in the repo files)

| scenario | G1-23 surv | G1-23 torso mean/max | G1-23 rate | R1 surv | R1 torso mean/max | R1 rate |
|---|---|---|---|---|---|---|
| lv_0p5 | 3/3 | 0.467 / 0.940 | 1.23 | 3/3 | 0.446 / 0.975 | 1.13 |
| lv_0p8 | 1/3 | 1.449 / 3.966 | 1.78 | 0/3 | 1.354 / 2.561 | 2.16 |
| an_0p25 | 3/3 | 0.317 / 0.463 | 0.48 | 3/3 | 0.353 / 0.515 | 0.72 |
| an_0p4 | 3/3 | 0.534 / 0.682 | 0.77 | 3/3 | 0.596 / 0.759 | 0.91 |
| andr_0p15 | 3/3 | 0.635 / 1.009 | 0.69 | 3/3 | 0.599 / 1.001 | 0.48 |
| lvdelay_5 | 1/1 | 0.050 / 0.195 | 0.55 | 1/1 | 0.040 / 0.125 | 0.58 |
| hz_30 | 1/1 | 0.043 / 0.164 | 0.61 | 1/1 | 0.045 / 0.130 | 0.51 |
| hz_25 | 1/1 | 0.043 / 0.170 | 0.68 | 1/1 | 0.055 / 0.153 | 0.75 |
| hz_80 | 1/1 | 0.041 / 0.096 | 0.43 | 1/1 | 0.050 / 0.123 | 0.36 |
| jit_10 | 3/3 | 0.038 / 0.124 | 0.53 | 3/3 | 0.049 / 0.121 | 0.41 |
| drop_40 | 3/3 | 0.046 / 0.153 | 1.11 | 3/3 | 0.068 / 0.187 | 0.81 |
| drop_60 | 1/3 | 0.089 / 0.498 | 2.38 | 2/3 | 0.138 / 0.991 | 2.06 |

Breaking-point scenarios: lv_X = base_lin_vel bias X m/s, an_X = anchor pos bias X m, andr = anchor drift, lvdelay_5 = lin vel 100 ms late, hz_N = control rate, jit_10 = +-10 ms jitter, drop_N = N % missed ticks.

## Prince profile on G1-23 (30 episodes per push level)

Run: `--push_scales 0,1,2,4 --episodes 30`. Push 0x: WARN (startup jump 0.68 rad, left hip pitch at step 0). Push 1x: WARN (limit overshoot 0.031 rad on the right ankle roll vs 0.02; target jump 1.12 rad/step on the right ankle pitch vs 0.5; startup 0.68). Push 2x: PASS (30/30). Push 4x: FAIL (7/30 survive).
That is consistent with Prince's 10 Dec numbers: 1.22 rad/step jump and 0.019 to 0.037 overshoot at 1x, and 4x fails.
The startup jump compares the start pose (reference frame 0) with the first PD target. It includes the steady PD offset, so it may not match how Prince measured it. Please confirm with him.

## Pre-existing finding

On the integration branch (PR #8), the default `obs_noise` scenario FAILs for the G1-23 dance1 policy: action_rate_max is 1.33 rad/step on the left ankle pitch, over the 1.2 limit. The same numbers come out before and after this change, because the refactor is bit-identical on all 18 default scenarios.

