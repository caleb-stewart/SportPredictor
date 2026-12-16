#!/usr/bin/env bash
# From the devbox, import a direct PDF link from the league's weekly report page.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
daily="$HOME/.local/share/sportpredictor/v4/daily/20261214"
python -m scripts.v4_whl_report "${1:?Official WHL report PDF URL required}" --daily "$daily"
rsync --ignore-existing -a "$daily/injuries/whl/" docker-ubuntu:.local/share/sportpredictor/v4/daily/20261214/injuries/whl/
systemctl --user start sportpredictor-v4-backup.service
