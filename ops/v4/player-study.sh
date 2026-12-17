#!/usr/bin/env bash
# Evaluate the latest historical data in an isolated process. No provider or API access.
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")/../.." && pwd -P)
root="$HOME/.local/share/sportpredictor/v4"
daily="$root/daily/20261214"
mkdir -p "$daily/player-study"
exec 8>"$root/.study.lock"
flock -n 8 || exit 0
if [[ -e "$daily/history/complete.json" && -e "$daily/player-study/complete.json" ]]; then exit 0; fi
finished=false
if [[ -e "$daily/history/complete.json" ]]; then finished=true; fi
sudo -n docker run --rm --user "$(id -u):$(id -g)" --network none \
    --memory=2g --cpus=1 --read-only --cap-drop ALL --security-opt no-new-privileges \
    --tmpfs /tmp:rw,nosuid,nodev,size=128m -w /worker \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e V4_COMMIT="$(cat "$release/COMMIT")" \
    -v "$release:/worker:ro" -v "$root/models:/data/models:ro" -v "$root/baseline:/data/baseline:ro" \
    -v "$daily:/data/daily/20261214:ro" -v "$daily/player-study:/data/daily/20261214/player-study" \
    --entrypoint python "$(cat "$release/IMAGE")" -m scripts.player_replay /data
if "$finished"; then
    "$release/ops/v4/offseason.sh"
    "$release/ops/v4/offseason.sh" skater-value
    "$release/ops/v4/offseason.sh" development
    printf '{"commit":"%s"}\n' "$(cat "$release/COMMIT")" > "$daily/player-study/complete.part"
    mv "$daily/player-study/complete.part" "$daily/player-study/complete.json"
fi
