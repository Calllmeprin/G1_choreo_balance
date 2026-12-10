# motion.npz (FAKE format, rehearsal)

One reference motion, sampled at the policy rate (50 Hz). numpy `.npz`, no pickles.

| key | shape | meaning |
|---|---|---|
| `fps` | scalar | must equal `control.policy_hz` |
| `joint_names` | [J] str | names of the columns below (any order; the evaluator re-orders by name) |
| `joint_pos` | [T, J] | rad |
| `joint_vel` | [T, J] | rad/s |
| `root_pos_w` | [T, 3] | pelvis position, world, m |
| `root_quat_w` | [T, 4] | pelvis orientation, world, **wxyz** |
| `anchor_pos_w` | [T, 3] | `anchor_body` (torso_link) position, world |
| `anchor_quat_w` | [T, 4] | `anchor_body` orientation, world, wxyz |
