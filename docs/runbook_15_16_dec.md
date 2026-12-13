# Runbook, 15–16 Dec (ICT): starter kit → qualifier submission

**v2, 11 Dec 02:00**: the pitch-pack runbook (as of 01:38) corrected after a dry run with a fake starter kit (`docs/day15_rehearsal_1211.md`). Changed rows are marked **(v2)**.

**Unverified:** the event's hours on 15 Dec. This plan assumes the technical handover is at 09:00–10:00 and the venue is open until ~20:00. Shift every row by the real offset. The only fixed time is the **qualifier deadline, 16 Dec 12:00**.

Roles:
- **Ness:** GPU and training. Writes the kit file, trains, exports. Owns NUBNIB.
- **Prince:** evaluation and checking. Runs the safety check and sim2sim on every ONNX, keeps the results table, checks the submission, and keeps the Q&A answers.

Rule for both: **only one GPU job at a time on NUBNIB** (a second one costs +50% time). CPU jobs (safety, render, export, retarget) run in parallel for free.

## Shell setup (Ness, once per terminal)

**(v2)** Use the ONE merged branch (kit adapter + DR + fixes): `ness/day15-prep` (based on `ness/integration-1211`). The `-obsspec` worktree lacks DR and the 11 Dec fixes. Dry run 11 Dec with a fake kit: kit file → organizer-checked submission in ~1 min machine time on the export-only path.

```bash
cd ~/src/G1_choreo_balance-prep1211          # (v2) branch ness/day15-prep
export MJP_DIR=$HOME/mujoco_playground-obsspec PYTHONPATH=$HOME/mujoco_playground-obsspec
export MUJOCO_PLAYGROUND_LOCAL_DIR=$HOME/mujoco_playground/.local
export PY=$HOME/mujoco_playground/.venv/bin/python TOOLS_PY=$HOME/src/G1_choreo_balance-ready/.venv-tools/bin/python
export ROBOT=g1_23        # or r1 / r1_26 once announced
python3 tools/preflight.py --quick            # (v2) PASS/FAIL of GPU, disk, pins, imports in 5 s
```

## Before 15 Dec (14 Dec evening)

| Who | What | Check |
|---|---|---|
| Ness | **Merge into one branch:** the kit adapter (`ness/obs-spec`, PR #5) and DR/smoothing (`ness/robust-continuity`, PR #7) live on different branches today, and the day-15 commands below need both (`KIT_SPEC` + `DR=robust`). Pick the best DR config from the overnight results. Today the work is spread over 6 worktrees | `git log -1` in that worktree; one CPU smoke with `KIT_SPEC` and `DR=robust` together; write the branch name on a sticky note |
| Ness | Fresh backup: `tools/backup_offmachine.sh` | SHA256 file exists |
| Prince | Print the Q&A list (`02_organizer_QA_questions.md`), and pick 3 candidate dance clips (in place, 10–30 s, one person, full body) | clips in `~/clips/` |
| Both | Charge laptops, power strip, ethernet adapter, a USB stick with the bundle `~/bearhuss_dist/bearhuss_bundle_latest.tar` | — |

## 15 Dec (Tue)

| Time | Ness | Prince |
|---|---|---|
| 08:30 | **(v2)** `python3 tools/preflight.py` (GPU idle, driver, disk, pins, imports, render), `git pull` on `ness/day15-prep`, set shell env | Install check on own laptop: `python tools/safety_check.py --help` with a venv that HAS mujoco (`pip install -r tools/requirements-tools.txt`) |
| 09:00–10:00 handover | Listen for robot, obs layout, control rate, ONNX format | Ask the Q&A list, **A and B first**. Write each answer down word for word. Photograph slides. |
| 10:00 | Write `robots/kits/kit_15dec_<robot>.yaml` from the template (20–40 min). **(v2)** Write `ours:` on EVERY term (aliases guess: `joint_pos` → relative). Kit "history length 3" = our `history: 2` (we count past frames) | Unzip the starter kit; `$TOOLS_PY tools/check_interface.py --spec robots/kits/kit_15dec_$ROBOT.yaml --robot $ROBOT`. **(v2)** `ADAPTER` lines are handled inside the ONNX: do not fix them by hand. Only `MISMATCH` (gains, rate, joint set) matter |
| 10:40 | Plan: `$TOOLS_PY robots/obs_spec.py plan --spec robots/kits/kit_15dec_$ROBOT.yaml` → EXPORT ONLY or RETRAIN. **(v2)** If the plan says `phase`/unknown term: stop, it is not a kit-file fix (Q&A #2) | Read the printed layout table against the kit docs, line by line (v2: frame-major kits print `+k*<frame width>` offsets). **Both sign off** before the GPU starts. |
| 10:50 | CPU smoke: `ROBOT=$ROBOT $PY tools/obs_spec_env_check.py --spec robots/kits/kit_15dec_$ROBOT.yaml` must print OK | If the organizers gave an eval script: run it on our existing ONNX now to learn its interface |
| 11:00 | **GPU job 1:** first clip, scratch, kit layout: `KIT_SPEC=robots/kits/kit_15dec_$ROBOT.yaml EXPORT=1 DR=robust PUSH_MULT=1.5 pipeline/new_clip.sh <clip1.csv> 3000` (~50 min) | Retarget the 3 candidate clips on CPU (GMR, or `video2motion/video_to_g1.py` for the license-clean path). Lint them. Note fps: for non-30 fps videos pass `SPEED=src_fps/30` |
| 11:00 path B | If the plan said EXPORT ONLY: export existing checkpoint (runbook 5a; rehearsal: export 18 s + adapter 1 s + validate 31 s), then go straight to warm-start fine-tunes | **(v2)** If the organizers gave an eval script: run it on `export/<kit file_name>` NOW (rehearsal: 1 s) |
| 12:00 | Lunch while GPU runs | Lunch |
| 12:00–12:50 | — | **(v2)** Prepare the safety command. `--train_xml` is OUR training MJCF (`CUDA_VISIBLE_DEVICES= $PY tools/sim2sim/export_mjcf.py --robot $ROBOT --out_dir runs/mjcf/${ROBOT}_mjcf`), NOT the kit's MJCF (torque motors; pass that as `--official_xml`). `runs/mjcf/` exists only in the ready worktree today |
| 12:50 | Job 1 done → validate: `$TOOLS_PY tools/validate_onnx.py --onnx <run>/export/<kit file_name> --spec robots/kits/kit_15dec_$ROBOT.yaml --realtime_s 30` | **(v2)** Safety on the TRAIN-layout file of the same export: `$TOOLS_PY tools/safety_check.py --robot $ROBOT --onnx <run>/export/policy_train_layout.onnx --motion <run>/ref.npz --train_xml runs/mjcf/${ROBOT}_mjcf/${ROBOT}_scene.xml --out_dir <run>/safety` (16–25 s per 20 s clip; it refuses the kit file with exit 2) |
| 13:00 | **First submittable ONNX.** Copy ONLY `<run>/export/<kit file_name>` to `~/submit/<date_time>/` with its run folder name. **(v2) Never `policy_train_layout.onnx`**: same tensor names and shape, passes every format check, falls in 2 s in the kit's eval (rehearsal) | Record survival 0/1/2×, body error, safety verdict in the results table |
| 13:00 | **GPU job 2 (v2):** clip 2 warm start from job 1 with the SAME kit + DR: `KIT_SPEC=robots/kits/kit_15dec_$ROBOT.yaml EXPORT=1 DR=robust PUSH_MULT=1.5 AUTO_RESUME=1 pipeline/new_clip.sh <clip2.csv> 1000 <run1>/train/model_2999.pt` (~15 min). Without KIT_SPEC it now stops in 10 s (`warmcheck`) | Watch job 1's `demo.mp4`; flag jerky joints |
| 13:20 | GPU job 3: clip 3 warm, or job 1 again with a second seed if it is marginal | Safety + sim2sim on job 2 |
| 14:00–17:00 | Fix what the safety check fails. Latency fail → more latency DR; joint limit → `cliptargets`/joint-limit weight; jerk → `smooth,lpf`. One change per run, 1000 warm iterations each | Run safety on every ONNX within 5 min of export. Keep a one-line log: run, change, verdict |
| 17:00 | Choose the qualifier candidate (best safety PASS, then best accuracy) | Second-person check of the candidate: file name, single file, shapes, runs in the organizers' eval if they have one |
| 17:30 | **Upload a provisional submission** if the system allows multiple uploads (safety net) | Confirm the upload went through (screenshot) |
| 18:00–22:00 | Night queue: longer runs (3000 warm) on the best config, full-length clips, second robot if still uncertain. Queue script, not by hand. **(v2)** `AUTO_RESUME=1` on every job; after a reboot `tools/resume_unfinished.sh --go --wait-gpu` | Go home. Rest. |
| 22:00 | Queue running, backup, sleep | — |

## 16 Dec (Wed), qualifier closes 12:00

| Time | Ness | Prince |
|---|---|---|
| 07:00 | Read the night queue results CSV; `tools/resume_unfinished.sh` (dry run) lists any run that died | Safety + sim2sim on every overnight ONNX (CPU, parallel; **(v2)** every CPU job with `CUDA_VISIBLE_DEVICES=`) |
| 08:00 | Pick the final candidate with Prince | Results table → one recommendation |
| 08:30 | Last fine-tune **only if** it finishes by 10:00 (1000 it = 15 min). Nothing new starts after 10:00 | Prepare the source package: repo at the commit that produced the ONNX, README with the train command, THIRD_PARTY.md |
| 10:00 | Freeze. Final validate on the exact file to upload | Independent re-run of safety on the uploaded file (download it back if possible) |
| 10:30 | **Submit** ONNX + source | Confirm, screenshot, note the time |
| 11:00 | Buffer for upload problems (1 h) | Buffer |
| 12:00 | **Deadline** | — |
| after | Retro: what broke, what to change for the final (18 Dec 09:00) | Start the pitch deck update with qualifier numbers |

## If things go wrong

| Problem | What to do |
|---|---|
| Robot is R1 26-DoF and kit wants head actions | `tools/adapt_onnx_joints.py` wraps an r1 ONNX to r1_26 without retraining (head action 0) |
| Obs layout only reorders/scales our terms | EXPORT ONLY path, 15 s, no GPU |
| Obs needs history or new terms | RETRAIN path, scratch 3000 it ≈ 50 min, then warm starts from that |
| **(v2)** Kit wants an older ONNX opset | the adapter down-converts to the kit file's `onnx.opset` (18 → 17 tested) |
| **(v2)** Kit gives only time/phase, no reference joints | not supported today: new Playground term + scratch retrain (1–2 h dev + 50 min GPU). Decide with Ness |
| **(v2)** Training died / NUBNIB rebooted | `pipeline/resume_run.sh <run>` continues from the newest loadable checkpoint (critic kept); `tools/resume_unfinished.sh` finds such runs |
| NUBNIB dies | AWS: `cloud/deploy.sh user@host`, then `bh smoke` on the host (bundle on the USB stick). Not tested on the organizers' AWS yet |
| Safety fails only at 40 ms latency | That scenario is optional in our gate. Ask the organizers what latency the real robot has (Q13) before spending GPU time |
| Clip too hard (falls at 2 s, like the tennis test) | Drop it; pick an in-place clip. Don't spend more than one run on it |

Verified 11 Dec 02:00 (v2): fake-kit dry run of rows 08:30–13:00 + job 2 on CPU (`docs/day15_rehearsal_1211.md`). Verified earlier (11 Dec): the commands above exist in the repo branches named in the notes, the safety check runs on CPU, ONNX export is single file. **Not verified:** event times, the organizers' kit format, AWS instance types, whether multiple uploads are allowed.
