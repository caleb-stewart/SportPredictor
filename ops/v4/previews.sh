#!/usr/bin/env bash
# Isolate the challenger and its pregame evidence from the app.
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")/../.." && pwd -P)
root="$HOME/.local/share/sportpredictor/v4"
output="$HOME/sportpredictor/data/reports/model-previews"
receipts="$root/daily/20261214/online-picks"
mkdir -p "$output" "$receipts"
exec 9>"$root/.preview.lock"
flock -n 9 || exit 0
sudo -n docker run --rm --user "$(id -u):$(id -g)" \
    --memory=2g --cpus=1 --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
    --tmpfs /tmp:rw,nosuid,nodev,size=128m -w /worker \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$release:/worker:ro" -v "$root/models:/data/models:ro" -v "$root/daily:/data/daily:ro" \
    -v "$receipts:/evidence" -v "$output:/output" --entrypoint python "$(cat "$release/IMAGE")" \
    -m scripts.preview_hockey /data /evidence /output/v4.json /worker/nhl-spec.json
