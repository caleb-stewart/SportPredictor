#!/usr/bin/env bash
# Run on Docker Ubuntu as caleb. Never expose the API environment to the model process.
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")/../.." && pwd -P)
root="$HOME/.local/share/sportpredictor/v4"
through=2026-12-14
daily="$root/daily/20261214"
mkdir -p "$daily"
exec 9>"$root/.worker.lock"
flock -n 9 || exit 0
late=''
if [[ ${1:-} == late ]]; then
    late=$(/usr/bin/python3 "$release/scripts/late_lineups.py" "$daily" "$root/shadow/20261214")
    [[ -n "$late" ]] || exit 0
fi
cd "$HOME/sportpredictor"
cooldowns='{}'
if [[ -f "$daily/cooldowns.json" ]]; then
    cooldowns=$(cat "$daily/cooldowns.json")
fi
mkdir -p "$daily/players"
known=$(find "$daily/players" -type f -name '[0-9]*.json' -printf '%f\n' | sed 's/\.json$//')
# Keep the export private and refuse to proceed on a failed database read.
sudo -n docker compose exec -T api python - "$through" "$cooldowns" "$known" "$late" < "$release/scripts/v4_feed.py" |
    sudo -n docker run --rm -i --user "$(id -u):$(id -g)" \
        --memory=2g --cpus=1 --read-only --cap-drop ALL --security-opt no-new-privileges \
        --tmpfs /tmp:rw,nosuid,nodev,size=128m -w /worker \
        -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
        -e PYTHONDONTWRITEBYTECODE=1 -e V4_COMMIT="$(cat "$release/COMMIT")" \
        -v "$release:/worker:ro" -v "$root/models:/data/models:ro" \
        -v "$root/shadow:/data/shadow" -v "$root/daily:/data/daily" \
        --entrypoint python "$(cat "$release/IMAGE")" -m scripts.v4_daily /data --through "$through"
