#!/usr/bin/env bash
# Pack everything that exists ONLY on the training laptop into one folder that
# can be copied to a USB drive or Google Drive, with checksums.
#   bash tools/backup_offmachine.sh [OUT_DIR]      (default ~/backup_YYYYMMDD_HHMM)
# Contents:
#   git/*.bundle   all branches of this repo and our Playground branches,
#                  including unpushed ones (restore: git clone X.bundle)
#   data/*.tar     checkpoints (logs/), motions, pipeline runs, clips, video outputs
#   SHA256SUMS     verify after copying: (cd <copy> && sha256sum -c SHA256SUMS)
set -euo pipefail
OUT="${1:-$HOME/backup_$(date +%Y%m%d_%H%M)}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PG="${PG:-$HOME/mujoco_playground}"
WORK="${WORK:-$HOME/g1_choreo_balance}"      # original logs/ and motions/
mkdir -p "$OUT/git" "$OUT/data"

echo "== git bundles"
git -C "$REPO" bundle create "$OUT/git/G1_choreo_balance_all.bundle" --all
# Playground: every local branch we know (ness-g23 is the 23-DoF/R1 one); missing ones are skipped, not fatal.
if git -C "$PG" rev-parse --git-dir >/dev/null 2>&1; then
  BR=()
  for b in main ness-w1 ness-tuned ness-g23; do
    git -C "$PG" show-ref --verify --quiet "refs/heads/$b" && BR+=("$b")
  done
  if ((${#BR[@]})); then
    git -C "$PG" bundle create "$OUT/git/mujoco_playground_ness.bundle" "${BR[@]}"
  else
    echo "   WARNING: no known branch in $PG, no Playground bundle"
  fi
else
  echo "   WARNING: $PG is not a git repo (set PG=...), no Playground bundle"
fi

echo "== data"
pack() {  # name dir
  local name="$1" dir="$2"
  if [[ -d "$dir" ]]; then
    tar -C "$(dirname "$dir")" -cf "$OUT/data/$name.tar" "$(basename "$dir")"
    echo "   $name.tar  <- $dir ($(du -sh "$dir" | cut -f1))"
  else
    echo "   skip $name (no $dir)"
  fi
}
pack checkpoints_logs "$WORK/logs"
pack motions          "$WORK/motions"
pack pipeline_runs    "$REPO/runs"
[[ "$REPO" != "$HOME/src/G1_choreo_balance" ]] && pack pipeline_runs_main "$HOME/src/G1_choreo_balance/runs"
pack clips            "$HOME/clips"
pack mp_retarget_out  "$HOME/src/mp_retarget/out"
pack gvhmr_outputs    "$HOME/src/GVHMR/outputs"

cat > "$OUT/README.txt" <<EOF
Backup made $(date -Iseconds) on $(hostname).
Repo HEAD: $(git -C "$REPO" rev-parse --abbrev-ref HEAD) @ $(git -C "$REPO" rev-parse --short HEAD)
Restore code:  git clone git/G1_choreo_balance_all.bundle G1_choreo_balance
               (then: git -C G1_choreo_balance branch -a)
Restore data:  tar -xf data/<name>.tar -C <parent dir>
Licenses: LAFAN1-derived files (motions, checkpoints) are CC BY-NC-ND 4.0;
keep this backup private. See THIRD_PARTY.md in the repo.
EOF
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
echo "== verify bundles"
for b in "$OUT"/git/*.bundle; do git bundle verify "$b" >/dev/null && echo "   ok $(basename "$b")"; done
echo "== done: $OUT ($(du -sh "$OUT" | cut -f1))"
echo "Copy:   rsync -a --progress \"$OUT\" /media/\$USER/<USB>/   (or cp -r)"
echo "Verify: (cd /media/\$USER/<USB>/$(basename "$OUT") && sha256sum -c --quiet SHA256SUMS && echo OK)"
