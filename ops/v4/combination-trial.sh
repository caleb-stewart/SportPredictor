#!/usr/bin/env bash
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$release"
bash ops/v4/nhl-schedule.sh | /usr/bin/python3 -B -m scripts.nhl_combination_trial
