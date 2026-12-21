#!/usr/bin/env bash
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$release"
exec 9>"$HOME/.local/share/sportpredictor/v4/.opportunity.lock"
flock -n 9 || exit 0
bash ops/v4/nhl-schedule.sh | /usr/bin/python3 -B -m scripts.nhl_opportunity_trial "$@"
