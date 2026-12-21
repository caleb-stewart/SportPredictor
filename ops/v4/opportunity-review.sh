#!/usr/bin/env bash
# Score only picks present in the verified off-host manifest.
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$release"
ssh -o BatchMode=yes -o ConnectTimeout=10 docker-ubuntu 'bash -s standard' <ops/v4/nhl-schedule.sh |
    /usr/bin/python3 -B -m scripts.nhl_opportunity_review
