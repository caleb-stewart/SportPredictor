#!/usr/bin/env bash
# Keep the archive and replay independent of V4 and of the original history study.
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")/../.." && pwd -P)
daily="$HOME/.local/share/sportpredictor/v4/daily/20261214"
if [[ ! -f "$daily/earlier/complete.json" ]]; then
    /usr/bin/python3 "$release/scripts/player_backfill.py" --earlier
fi
if [[ -f "$daily/history/complete.json" && -f "$daily/earlier/complete.json" ]]; then
    "$release/ops/v4/offseason.sh" earlier
fi
