#!/usr/bin/env bash
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$release"
exec 9>"$HOME/.local/share/sportpredictor/v4/.starter-close.lock"
flock -n 9 || exit 0
if /usr/bin/python3 -B -m scripts.nhl_late_starters --due; then
    bash ops/v4/nhl-schedule.sh | /usr/bin/python3 -B -m scripts.nhl_late_starters
else
    code=$?
    if [[ "$code" != 3 ]]; then exit "$code"; fi
fi
