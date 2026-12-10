#!/usr/bin/env bash
# sync_from_remote.sh — run on the LAPTOP: pull runs (checkpoints, ONNX, eval CSVs, videos, logs)
# from a cloud host into  <repo>/remote_runs/<host>/ . Safe to repeat: only files that are new or
# whose size changed are copied. Needs only ssh + tar on both ends (no rsync).
#   cloud/sync_from_remote.sh ubuntu@1.2.3.4                 one pull
#   WATCH=300 cloud/sync_from_remote.sh ubuntu@1.2.3.4       pull every 5 min until Ctrl-C
#   ONLY=dance2_subject1_1215_0930 ...                       just one run folder
#   LIGHT=1 ...  newest model_*.pt per run only (plus ONNX, CSV, JSON, video, logs)
#   SSH_OPTS="-i ~/.ssh/aws.pem"  REMOTE_RUNS=bearhuss/runs  DEST=...
set -euo pipefail
HOST="${1:?usage: sync_from_remote.sh user@host}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_RUNS="${REMOTE_RUNS:-bearhuss/runs}"
DEST="${DEST:-$(dirname "$HERE")/remote_runs/${HOST#*@}}"
# shellcheck disable=SC2206
SSH=(ssh ${SSH_OPTS:-} -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new)
mkdir -p "$DEST"

# Remote side: list "size<TAB>path" of wanted files.
LIST_CMD="cd $REMOTE_RUNS && find ./${ONLY:-} -type f \\( -name '*.pt' -o -name '*.onnx' -o -name '*.json' \
 -o -name '*.csv' -o -name '*.mp4' -o -name '*.log' -o -name '*.yaml' -o -name '*.npz' -o -name '*.png' \
 -o -name 'events.out.tfevents*' \\) -printf '%s\t%p\n'"

one_pull() {
  local all want n
  all="$("${SSH[@]}" "$HOST" "$LIST_CMD")"
  if [[ "${LIGHT:-0}" == 1 ]]; then   # keep only the newest model_*.pt per directory
    all="$(awk -F'\t' '
      $2 ~ /\/model_[0-9]+\.pt$/ { d=$2; sub(/\/[^\/]*$/, "", d); it=$2; sub(/.*model_/, "", it); sub(/\.pt$/, "", it);
                                   if (!(d in best) || it+0 > best[d]+0) { best[d]=it; line[d]=$0 }; next }
      { print } END { for (d in line) print line[d] }' <<<"$all")"
  fi
  # only files missing locally or with a different size
  want="$(while IFS=$'\t' read -r size path; do
            [[ -z "$path" ]] && continue
            f="$DEST/${path#./}"
            [[ -f "$f" && "$(stat -c %s "$f")" == "$size" ]] || echo "$path"
          done <<<"$all")"
  n="$(grep -c . <<<"$want" || true)"
  if (( n > 0 )); then
    "${SSH[@]}" "$HOST" "cd $REMOTE_RUNS && tar cf - -T -" <<<"$want" | tar xf - -C "$DEST"
  fi
  echo "== $(date +%T) $HOST:$REMOTE_RUNS -> $DEST: $n file(s) copied; now $(find "$DEST" -name '*.pt' | wc -l) .pt, $(find "$DEST" -name '*.onnx' | wc -l) .onnx"
}
if [[ -n "${WATCH:-}" ]]; then
  while true; do one_pull || echo "!! pull failed, will retry"; sleep "$WATCH"; done
else
  one_pull
fi
