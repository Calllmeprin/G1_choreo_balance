#!/usr/bin/env bash
# deploy.sh — run on the LAPTOP: copy the bundle to a GPU host and install it there, one command.
#   cloud/deploy.sh ubuntu@1.2.3.4 [install.sh args: --docker|--native --flavor X --no-smoke]
#   SSH_OPTS="-i ~/.ssh/aws.pem"  BUNDLE=~/bearhuss_dist/bearhuss_bundle_latest.tar
# Copy with rsync --partial if installed (resumable), else scp; install output is also saved to ~/bearhuss_install.log on the host.
set -euo pipefail
HOST="${1:?usage: deploy.sh user@host [install args]}"; shift
BUNDLE="${BUNDLE:-$HOME/bearhuss_dist/bearhuss_bundle_latest.tar}"
SSH_OPTS="${SSH_OPTS:-}"
[[ -f "$BUNDLE" ]] || { echo "no bundle at $BUNDLE; run cloud/make_bundle.sh first"; exit 1; }
SSH=(ssh $SSH_OPTS -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new)
echo "== copying $(du -hL "$BUNDLE" | cut -f1) to $HOST"
for i in 1 2 3 4; do
  if command -v rsync >/dev/null; then   # resumable
    rsync -L --partial --progress -e "${SSH[*]}" "$BUNDLE" "$HOST:bearhuss_bundle.tar" && break
  else
    scp ${SSH_OPTS:-} "$(readlink -f "$BUNDLE")" "$HOST:bearhuss_bundle.tar" && break
  fi
  echo "rsync failed, retry $i"; sleep $((i * 5))
done
"${SSH[@]}" -t "$HOST" "rm -rf bearhuss_bundle && tar xf bearhuss_bundle.tar && bash bearhuss_bundle/install.sh $* 2>&1 | tee ~/bearhuss_install.log"
echo "== done. ssh $HOST, then: source ~/bearhuss/env.sh && bh help"
