#!/usr/bin/env bash
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")/../.." && pwd -P)
root="$HOME/.local/share/sportpredictor/v4"
dest="$root/daily/20261214/nhl-refresh-trial"
mkdir -p "$dest"
exec 9>"$root/.refresh-trial.lock"
flock -n 9 || exit 0
sudo -n docker run --rm --user "$(id -u):$(id -g)" \
    --memory=2g --cpus=1 --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
    --tmpfs /tmp:rw,nosuid,nodev,size=128m -w /worker \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$release:/worker:ro" -v "$root/models:/data/models:ro" -v "$root/daily:/data/daily:ro" \
    -v "$dest:/evidence" --entrypoint python "$(cat "$release/IMAGE")" \
    -m scripts.nhl_refresh_trial "$@"
