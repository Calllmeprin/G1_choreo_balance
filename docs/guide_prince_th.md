# คู่มือโค้ด BearHuss สำหรับ Prince (Windows / CPU)

เขียน 11 ธ.ค. 2026 ตอนรีวิวรอบสองของ PR #5–#9. อ่านจบใน~15 นาที.
สั้นๆ: **Linux+GPU ใช้เทรน, Windows+CPU ใช้ตรวจ** (validate, safety gate, obs spec, ต่อคลิป).
ทุกอย่างที่ Prince ต้องรันบน Windows เป็น Python ล้วน ไม่ต้องมี GPU ไม่ต้องมี bash.

---

## 1. Pipeline ทำอะไร (จากวิดีโอไปถึงไฟล์ส่ง)

```
วิดีโอ ─► GVHMR+GMR / MediaPipe+IK ─► CSV ของ G1-29 (36 คอลัมน์, 30 fps)
       ─► [retarget: drop | ik] ─► CSV ของหุ่นเป้าหมาย (G1-23 / R1)
       ─► prep_motion.py (ตัด, เร่ง/ช้า, lint) ─► ref.npz (50 Hz)
       ─► เทรน PPO ใน MuJoCo Playground (GPU, Linux)
       ─► eval/benchmark.py (survival, body error, ผลัก 0/1/2x)
       ─► export_policy.py ─► policy.onnx + deploy_spec.json
       ─► [kit] onnx_io_adapter.py ─► ไฟล์ .onnx ตาม layout ผู้จัด (ไฟล์ส่งจริง)
       ─► validate_onnx.py + safety_check.py ─► PASS/FAIL
```

แต่ละขั้น:

- **retarget** (`tools/retarget/`, PR #9): G1-23/R1 มีข้อต่อน้อยกว่า G1-29
  - `drop` = ลอกมุมข้อต่อตามชื่อ ข้อที่ไม่มีก็ทิ้ง (ลำตัวเอียงผิดได้ถึง ~30°)
  - `ik` = แก้ IK ทั้งตัวบนหุ่นเป้าหมาย ให้ลำตัว/เท้า/มือตรงกับต้นฉบับ
- **prep_motion** (`pipeline/prep_motion.py`): ตัดช่วง `START_S/END_S`, เร่ง/ช้า `SPEED`, lint (ล้ม, หมุนเร็ว, เอียง) แล้วแปลงเป็น `ref.npz`
- **train** (`pipeline/new_clip.sh`): ทั้งหมดในคำสั่งเดียว (Linux เท่านั้น)
- **export** (`pipeline/export_policy.py`): ได้ TorchScript + ONNX ไฟล์เดียว + `deploy_spec.json` แล้วเช็ค parity (ต้อง ~1e-6)
- **kit adapter** (`tools/onnx_io_adapter.py`): หุ้ม net ด้วย Gather/Mul/Add ให้รับ input/ส่ง output ตามที่ผู้จัดกำหนด (15 ธ.ค.)
- **safety gate** (`tools/safety_check.py`, PR #6): รัน ONNX ใน MuJoCo บน CPU ภายใต้การรบกวน (ผลัก, latency, gain, แรงเสียดทาน, มวล, โมเดลทางการของ Unitree) แล้วตัดสิน PASS/FAIL

## 2. สัญญา (contract) ที่ต้องจำ

ถ้าจำได้ 5 ข้อนี้ จะไม่โดน bug แบบเงียบ:

1. **ลำดับ joint** มีที่เดียว: `robots/<robot>.yaml` → `joints:` ทุกไฟล์อื่น (profile, obs, action, CSV) ใช้ลำดับนี้
2. **action**: `q_target = default_pos + action_scale * action` (ต่อ joint, ค่าใน yaml)
3. **obs** (default, ของเรา): `command(2nj) | anchor_pos(3) | anchor_ori(6) | lin_vel(3) | ang_vel(3) | joint_pos_rel(nj) | joint_vel(nj) | last_action(nj)`
   - G1-23 = 130, R1 = 135 ช่อง (ไม่มี state estimation: 124 / 129)
4. **last_action** = output ของ ONNX รอบที่แล้ว **ป้อนกลับตรงๆ** ถ้าเทรนด้วย `lpf` ตัวกรองถูก "อบ" ไว้ใน ONNX แล้ว ห้ามกรองซ้ำ
5. **R1 สูงกว่า/เตี้ยกว่า G1**: Playground คูณตำแหน่ง root ของ **ทุก** CSV ด้วย 0.9377 (R1/G1 pelvis-to-sole)
   - CSV ของ G1-29 → ถูกต้องอัตโนมัติ
   - CSV ที่เป็นขนาด R1 อยู่แล้ว (ผลจาก IK) → `prep_motion` หารคืนให้เอง (PR #9) อย่าหารเองซ้ำ

## 3. แผนที่ไดเรกทอรี

| โฟลเดอร์ | มีอะไร | Prince ใช้บน Windows? |
|---|---|---|
| `robots/` | config หุ่น (`g1_23.yaml`, `r1.yaml`, ...), `obs_spec.py`, `kits/` (spec ผู้จัด), `profiles/` (สำหรับ safety) | ✓ |
| `robots/kits/rehearsal/` | kit ปลอม A/B/C สำหรับซ้อม 15 ธ.ค. | ✓ |
| `tools/safety_check.py`, `tools/safety/` | safety gate + `default.yaml` (threshold) | ✓ หลัก |
| `tools/validate_onnx.py` | เช็คไฟล์ ONNX: ไฟล์เดียว, ชื่อ/shape, latency | ✓ หลัก |
| `tools/onnx_io_adapter.py` | หุ้ม ONNX เป็น layout ผู้จัด | ✓ |
| `tools/routine/chain_clips.py` | ต่อหลายคลิปเป็น routine + `.seams.json` | ✓ |
| `tools/sim2sim/` | export MJCF (Linux) / รัน ONNX ใน MuJoCo เปล่า (Windows ได้) | ✓ |
| `tools/retarget/` | IK retarget (CPU, ต้องมี MJCF ที่ export ไว้) | ได้ แต่ปกติรันบน Linux |
| `pipeline/` | `new_clip.sh`, `prep_motion.py`, `export_policy.py`, `dr.py` (DR + lpf) | `prep_motion.py --lint_only` เท่านั้น |
| `eval/` | benchmark (ต้องมี Playground) + `seams.py` | ไม่ |
| `patches/playground/` | patch ของ Playground (G1-23, R1, OBS_SPEC) | ไม่ |
| `docs/day15_obs_runbook.md` | ขั้นตอนวันที่ 15 ธ.ค. | อ่าน |
| `runs/` | ผลรัน (ไม่อยู่ใน git) | — |

## 4. ติดตั้งบน Windows (ครั้งเดียว)

ใช้ PowerShell, Python 3.12 64-bit. **วาง repo ใน path ภาษาอังกฤษสั้นๆ** เช่น `C:\bh\G1_choreo_balance`
(ห้ามอยู่ใน OneDrive / โฟลเดอร์ชื่อไทย: MuJoCo อ่าน XML ใน path ที่มีอักษรไม่ใช่ ASCII ไม่ได้)

```powershell
cd C:\bh
git clone https://github.com/Calllmeprin/G1_choreo_balance.git
cd G1_choreo_balance
py -3.12 -m venv .venv-tools
.venv-tools\Scripts\python -m pip install -r tools\requirements-tools.txt
$env:PYTHONUTF8 = "1"     # ให้ Python อ่าน/เขียนไฟล์เป็น UTF-8 (Windows ไทยใช้ cp874)
.venv-tools\Scripts\python -m pytest -q
```

- เรียก `.venv-tools\Scripts\python` ตรงๆ ไม่ต้อง `Activate.ps1` (เลี่ยง ExecutionPolicy error)
- เทสต์ที่ต้องใช้ bundle (`runs\mjcf\...`) หรือ Playground จะ **skip** ไม่ใช่ fail: ปกติ
- bundle สำหรับ safety: แตก `g1_23_mjcf_policy_20261210.zip` / `r1_mjcf_policy_20261210.zip` ไปที่ `runs\mjcf\` (ไฟล์ทีม ห้ามเผยแพร่: มี LAFAN-derived data)

## 5. คำสั่งที่ใช้บ่อย (Windows)

ตั้ง alias ก่อน: `$PY = ".venv-tools\Scripts\python"`

### 5.1 ตรวจไฟล์ ONNX (วินาที)

```powershell
& $PY tools\validate_onnx.py --onnx runs\x\export\policy.onnx --robot g1_23
& $PY tools\validate_onnx.py --onnx runs\x\export\policy.onnx --spec robots\kits\kit_15dec_g1_23.yaml --realtime_s 30 --json runs\x\export\validate.json
```

PASS = ไฟล์เดียว (ไม่มี `.onnx.data`), ชื่อ/shape/dtype ตรง, output finite + deterministic, latency CPU ผ่าน budget

### 5.2 Safety gate (นาที)

```powershell
& $PY tools\safety_check.py --robot g1_23 `
    --onnx runs\mjcf\g1_23_mjcf\policy.onnx --motion runs\mjcf\g1_23_mjcf\ref.npz `
    --train_xml runs\mjcf\g1_23_mjcf\g1_23_scene.xml --out_dir runs\safety_g1_23
& $PY tools\safety_check.py ... --scenarios nominal,push_1x --quick        # เร็ว
& $PY tools\safety_check.py ... --set thresholds.action_rate_max_rad=0.5 `
    --set thresholds.joint_limit_margin_min_rad=-0.02                      # threshold ของ Prince
& $PY tools\safety_check.py ... --plugins my_checks.py                    # check เพิ่มเอง (@check)
```

- exit 0 = PASS, 1 = FAIL, 2 = input ผิด (อ่านข้อความบรรทัดแรก)
- ผลอยู่ใน `report.md` + `report.json`
- **ทดสอบ `policy_train_layout.onnx` เสมอเมื่อเป็น export แบบ kit** ไม่ใช่ไฟล์ส่ง (ดูข้อ 6)

### 5.3 Obs spec ของผู้จัด (15 ธ.ค.)

```powershell
& $PY robots\obs_spec.py plan --spec robots\kits\kit_15dec_g1_23.yaml
& $PY tools\onnx_io_adapter.py --onnx runs\x\export\policy_train_layout.onnx `
    --spec robots\kits\kit_15dec_g1_23.yaml --robot g1_23 --out runs\x\export\policy.onnx
```

- `plan` บอก **EXPORT ONLY** (ใช้ checkpoint เดิมได้) หรือ **RETRAIN** (ต้องเทรนใหม่บน Linux)
- adapter เช็คเองว่าไฟล์ที่หุ้มแล้ว = numpy reference (diff ~1e-6) ถ้า > 1e-5 → exit 1

### 5.4 ต่อคลิปเป็น routine

```powershell
& $PY tools\routine\chain_clips.py tools\routine\example_routine.yaml --out runs\routines\r1.csv
```

- ได้ `r1.csv` + `r1.seams.json` (เวลารอยต่อ) ส่งให้ฝั่ง Linux เทรนด้วย `new_clip.sh`
- CSV ถูก `.gitignore` (`*.csv`) → ส่งผ่าน zip/drive ไม่ใช่ git
- tool ของ Prince ที่สร้าง CSV เอง: 30 fps, ไม่มี header, `pos(3) quat xyzw(4) joints(29)` ถ้าไม่ใช่ 30 fps ให้ใส่ `"fps"` ใน `.seams.json` (new_clip.sh อ่านให้แล้ว)

### 5.5 Lint คลิป (ไม่ต้องมี Playground)

```powershell
& $PY pipeline\prep_motion.py --input_csv my_clip.csv --out_dir runs\lint_x --robot g1_23 --lint_only
```

## 6. Failure modes ที่เจอบ่อย

| อาการ | สาเหตุ | แก้ |
|---|---|---|
| `safety_check` exit 2 "KIT-layout file" | ป้อนไฟล์ส่ง (layout ผู้จัด) ให้ tool ที่สร้าง obs แบบของเรา | ใช้ `policy_train_layout.onnx` จาก export เดียวกัน |
| `safety_check` exit 2 "EXPORT_FAILED.txt exists" | export ตัวนั้นตก parity/config/contract แล้ว แต่ไฟล์ยังอยู่ | export ใหม่บน Linux, อย่าส่งไฟล์จากโฟลเดอร์นั้น |
| `obs layout adds up to X, ONNX input is Y` | ใช้ profile ผิดหุ่น หรือ policy เทรนแบบ NO_SE/kit | เช็ค `--robot`, `deploy_spec.json` → `obs_width_expected` |
| validate: `external tensors` / `single_file FAIL` | export เก่าที่เขียน `policy.onnx.data` แยก | `validate_onnx.py --write_single_file OUT.onnx` |
| หุ่นล้มทันทีใน sim แต่ parity ผ่าน | ป้อน `last_action` ผิด (กรองซ้ำ, ใส่ 0, ใส่ค่าก่อน clip) | ป้อน output ONNX รอบก่อนตรงๆ (contract ข้อ 4) |
| `UnicodeDecodeError` / ตัวอักษรเพี้ยน | Windows อ่านไฟล์เป็น cp874 | `$env:PYTHONUTF8="1"` |
| MuJoCo `could not open file` ทั้งที่ไฟล์มี | path มีภาษาไทย / OneDrive / ยาวเกิน 260 ตัว | ย้าย repo ไป `C:\bh\...` |
| `bash: $'\r': command not found` (WSL/Git Bash) | git แปลง `.sh` เป็น CRLF | repo มี `.gitattributes` แล้ว: commit/stash งานค้างก่อน แล้ว `git rm -r --cached . ; git reset --hard` |
| `PermissionError` ตอนเขียน .onnx | ไฟล์ถูกเปิดค้างใน Netron/โปรแกรมอื่น | ปิดโปรแกรมนั้นก่อน |
| YAML พังเมื่อใส่ path `"C:\new\x"` | `\n` ใน double quote คือ newline | ใช้ `'C:\new\x'` หรือ `C:/new/x` |
| R1 ยืนลอย/จม หรือเท้าไถล | CSV ขนาด R1 ถูกคูณ 0.9377 ซ้ำ หรือ CSV G1 ไม่ถูกคูณ | ส่ง CSV ผ่าน `prep_motion.py` เท่านั้น (ดู `csv_native` ใน `lint.json`) |
| clip จาก kit ใช้ไม่ได้ / joint ผิดตัว | (บั๊กเก่า แก้แล้ว 11 ธ.ค.) clip ต่อ joint ไม่ถูกสลับตามลำดับ joint ของ kit | ใช้ branch `ness/review2-1211` ขึ้นไป |
| `routine fps 50 != 30` | `chain_clips` ต้องออก 30 fps (new_clip.sh ถือว่า 30) | ลบ `fps:` ออก หรือใส่ 30 (ใส่ fps ต้นทางต่อคลิปใน `clips[].fps`) |

## 7. ใครทำอะไร / ไปดูที่ไหน

- PR ทั้งหมด: https://github.com/Calllmeprin/G1_choreo_balance/pulls (#3 base, #5 obs spec, #6 safety, #7 DR/routine, #8 รวม, #9 IK)
- threshold ของ safety ยังเป็นค่าเดา จนกว่าผู้จัดประกาศ 15 ธ.ค.: แก้ผ่าน `--set` / `--config` ไม่ต้องแก้โค้ด
- เทรน/GPU = เครื่อง NUBNIB ของ Ness (Linux) Prince ไม่ต้องรัน `new_clip.sh`
- Deadline: prelim 16 ธ.ค. 12:00, final 18 ธ.ค. 09:00 (ICT) ไฟล์ส่ง = ONNX **ไฟล์เดียว**
