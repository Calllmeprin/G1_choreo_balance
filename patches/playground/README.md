# MuJoCo Playground reward variants

Our Playground changes live only as local branches on the training laptop
(`~/mujoco_playground`, origin = google-deepmind). These patches let any machine
rebuild them. Base: upstream `main` @ `e8fd2fb4b0372960b0fa785e08c31f1e0960b44e`.

| Branch | Commit | Change (`tasks/whole_body/tracking/task.py`) |
|---|---|---|
| `ness-w1` (used for event runs) | `a475ac3` | `motion_global_root_pos` weight 0.5 -> 1.0, std stays 0.3 |
| `ness-tuned` (`rootpos` in README) | `a64988c` | same weight, std 0.3 -> 0.15 |

```bash
git clone https://github.com/google-deepmind/mujoco_playground ~/mujoco_playground
cd ~/mujoco_playground
git switch -c ness-w1 e8fd2fb4b0372960b0fa785e08c31f1e0960b44e
git am /path/to/G1_choreo_balance/patches/playground/ness-w1/*.patch
git rev-parse HEAD   # tree must match a475ac3 (commit hash differs if committer differs)
```

`env_lock/playground_commit.txt` and `env_lock/playground_uv.lock` pin the rest of
the environment.
