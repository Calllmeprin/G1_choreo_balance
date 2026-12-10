#!/usr/bin/env bash
# sync_from_remote.sh — run on the LAPTOP: pull runs (checkpoints, ONNX, eval CSVs, videos, logs)
# from a cloud host into  <repo>/remote_runs/<host>/ . Safe to repeat; only new/changed files move.
#   cloud/sync_from_remote.sh ubuntu@1.2.3.4                 one pull
#   WATCH=300 cloud/sync_from_remote.sh ubuntu@1.2.3.4       pull every 5 min until Ctrl-C
#   ONLY=dance2_subject1_1215_0930 ...                       just one run folder
#   LIGHT=1 ...  skip intermediate checkpoints (keep only the newest model_*.pt per run + ONNX)
#   SSH_OPTS="-i ~/.ssh/aws.pem"  REMOTE_RUNS=bearhuss/runs  DEST=...
set -euo pipefail
HOST="${1:?usage: sync_from_remote.sh user@host}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_RUNS="${REMOTE_RUNS:-bearhuss/runs}"
DEST="${DEST:-$(dirname "$HERE")/remote_runs/${HOST#*@}}"
SSH=(ssh ${SSH_OPTS:-} -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new)
mkdir -p "$DEST"
src="$HOST:$REMOTE_RUNS/${ONLY:+$ONLY/}"
dst="$DEST/${ONLY:+$ONLY/}"
filters=(--include='*/' --include='*.pt' --include='*.onnx' --include='*.json' --include='*.csv'
         --include='*.mp4' --include='*.log' --include='*.yaml' --include='*.npz' --include='*.png'
         --include='events.out.tfevents*' --exclude='*')
one_pull() {
  if [[ "${LIGHT:-0}" == 1 ]]; then
    # newest checkpoint per train/ dir, listed on the remote
    "${SSH[@]}" "$HOST" "cd $REMOTE_RUNS && for d in \$(find ${ONLY:-.} -name 'model_*.pt' -printf '%h\n' | sort -u); do ls \$d/model_*.pt | sed -E 's/.*model_([0-9]+)\.pt\$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2; done" \
      | sed "s|^${ONLY:+$ONLY/}||; s|^\./||" > "$DEST/.keep_pt"
    rsync -az --partial --prune-empty-dirs -e "${SSH[*]}" --include-from=<(sed 's|^|/|' "$DEST/.keep_pt") \
      --exclude='*.pt' "${filters[@]}" "$src" "$dst"
  else
    rsync -az --partial --prune-empty-dirs -e "${SSH[*]}" "${filters[@]}" "$src" "$dst"
  fi
  echo "== $(date +%T) synced $HOST:$REMOTE_RUNS -> $DEST ($(find "$DEST" -name '*.pt' | wc -l) .pt, $(find "$DEST" -name '*.onnx' | wc -l) .onnx)"
}
if [[ -n "${WATCH:-}" ]]; then
  while true; do one_pull || echo "!! pull failed, will retry"; sleep "$WATCH"; done
else
  one_pull
fi
