#!/usr/bin/env bash
# Research host, after the daily expanded input archive arrives.
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$release"
root="$HOME/.local/share/sportpredictor/v4"
day=$(date -u +%F)
[[ "$day" < 2027-07-01 ]] || exit 0
dir="$root/research/opportunity"
mkdir -p "$dir"/{counts,packets}
exec 9>"$dir/.lock"
flock -n 9 || exit 0
slate="$root/research/expanded/slates/$day.json"
test -s "$slate"
if ! grep -Fq "\"game_date\": \"$day\"" "$slate"; then
    echo "No games scheduled on $day"
    exit 0
fi
export PYTHONPATH="$root/research/pregame-prices/lib:." OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RSYNC_RSH='ssh -o BatchMode=yes -o ConnectTimeout=10'
py="$HOME/Projects/SportPredictor/.venv/bin/python"
file="inputs-$day.json"
packet="$dir/packets/$file"
if [[ ! -s "$packet" ]]; then
    ssh -o BatchMode=yes -o ConnectTimeout=10 docker-ubuntu 'bash -s penalty' <ops/v4/nhl-schedule.sh |
        "$py" -B -m scripts.nhl_opportunity_inputs "$day" "$packet"
fi
cd "$dir"
remote=.local/share/sportpredictor/v4
target="$remote/daily/20261214/nhl-opportunity-trial"
manifest="archive-$day-$(date -u +%H%M%S).sha256"
sha256sum counts/*.json packets/*.json >"$manifest.part"
mv "$manifest.part" "$manifest"
rsync -a --ignore-existing counts packets "$manifest" "docker-ubuntu:$remote/research/opportunity/"
ssh -o BatchMode=yes docker-ubuntu "cd $remote/research/opportunity && sha256sum -c --quiet $manifest"
rsync -a --ignore-existing "$packet" "docker-ubuntu:$target/"
(cd packets; sha256sum "$file") | ssh -o BatchMode=yes docker-ubuntu "cd $target && sha256sum -c -"
