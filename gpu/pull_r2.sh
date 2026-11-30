#!/bin/bash
# Run ON THIS MAC: copy results/r2/ back from a round-2 pod. Safe to run repeatedly while the job runs: it only adds
# and updates files (no --delete), skips files still being written (*.tmp*), and resumes partial transfers.
#   bash gpu/pull_r2.sh <host> <port> [dir=results/r2]
# With another dir (e.g. results/r2_cpl) its sigma/ and power/ are skipped: they are copies of files pushed from here.
# Both pods write to results/r2/ with distinct names (runs_real.jsonl / runs_resynth.jsonl, rows/real|resynth/,
# r2_job_real.* / r2_job_resynth.*), so pulling both into one directory does not collide, except summary.json, which
# each pod writes for its own half: rerun  python experiments/r2_summary.py  locally after pulling both.
set -euo pipefail
HOST=${1:?host}; PORT=${2:?port}; DIR=${3:-results/r2}
cd "$(dirname "$0")/.."
mkdir -p "$DIR"
EXC=""
[ "$DIR" = results/r2 ] || EXC="--exclude sigma/ --exclude power/"
# shellcheck disable=SC2086
rsync -az --partial --stats --exclude '*.tmp' --exclude '*.tmp.npz' --exclude summary.json $EXC \
  -e "ssh -p $PORT -o StrictHostKeyChecking=accept-new -i $HOME/.ssh/id_ed25519" \
  root@"$HOST":/workspace/SAE/"$DIR"/ "$DIR"/
ls "$DIR" | grep -E 'DONE|FAILED|ALERT|STOP_FAILED' || echo "(no DONE/FAILED marker yet)"
for f in "$DIR"/runs_*.jsonl; do [ -f "$f" ] && echo "$(wc -l < "$f") rows in $f"; done
du -sh "$DIR"
