# MuJoCo Playground reward variants

Our Playground changes live only as local branches on the training laptop
(`~/mujoco_playground`, origin = google-deepmind). These patches let any machine
rebuild them. Base: upstream `main` @ `e8fd2fb4b0372960b0fa785e08c31f1e0960b44e`.

| Branch | Commit | Change (`tasks/whole_body/tracking/task.py`) |
|---|---|---|
| `ness-w1` (used for event runs) | `a475ac3` | `motion_global_root_pos` weight 0.5 -> 1.0, std stays 0.3 |
| `ness-tuned` (`rootpos` in README) | `a64988c` | same weight, std 0.3 -> 0.15 |
| `ness-g23` (on top of `ness-w1`) | `397529e` | `G1_VARIANT=23` env var: 23-DoF G1 (deletes waist roll/pitch, wrist pitch/yaw); `csv_to_npz` maps 29-joint CSVs by name and no longer truncates silently. Default (`29`) behaves exactly like `ness-w1`. |
| `ness-obsspec` (on top of `ness-g23` @ `4db91a2`) | `a251e81` | `OBS_SPEC` env var / `g1_env(obs_spec_path=)`: actor obs built from an organizer spec compiled by `robots/obs_spec.py` (term list/order, history, clip; new terms projected_gravity, base_quat, ref_joint_pos/vel, joint_pos_abs). Unset = identical to `ness-g23`. Pushed to the private remote `Nessilar01/mujoco_playground-ness`. |

```bash
git clone https://github.com/google-deepmind/mujoco_playground ~/mujoco_playground
cd ~/mujoco_playground
git switch -c ness-w1 e8fd2fb4b0372960b0fa785e08c31f1e0960b44e
git am /path/to/G1_choreo_balance/patches/playground/ness-w1/*.patch
# for G1 23-DoF support use ness-g23/*.patch instead (it includes the ness-w1 commit)
git rev-parse HEAD   # tree must match a475ac3 (commit hash differs if committer differs)
```

`env_lock/playground_commit.txt` and `env_lock/playground_uv.lock` pin the rest of
the environment.
