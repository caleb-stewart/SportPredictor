#!/usr/bin/env bash
# Run on the research host using its immutable sources and a read-only Home Lab schedule.
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")/../.." && pwd -P)
root="$HOME/.local/share/sportpredictor/v4"
dir="$root/research/expanded"
day=$(date -u +%F)
[[ "$day" < 2027-07-01 ]] || exit 0
mkdir -p "$dir"/{slates,packets,shots,events,discipline}
exec 9>"$dir/.lock"
flock -n 9 || exit 0
cd "$release"
export PYTHONPATH="$root/research/pregame-prices/lib:." OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RSYNC_RSH='ssh -o BatchMode=yes -o ConnectTimeout=10'
py="$HOME/Projects/SportPredictor/.venv/bin/python"
remote=.local/share/sportpredictor/v4
slate="$dir/slates/$day.json"
packet="$dir/packets/inputs-$day.json"
if [[ "$1" == feeds ]]; then
    [[ -s "$slate" ]] || exit 0
    rsync -a "docker-ubuntu:$remote/daily/20261214/cooldowns.json" "$root/daily/20261214/"
    "$py" -B -m scripts.nhl_expanded_feeds
elif [[ "$1" == prepare ]]; then
    if [[ ! -s "$packet" ]]; then
        bash ops/v4/backup.sh
        ssh -o BatchMode=yes -o ConnectTimeout=10 docker-ubuntu 'bash -s expanded' <ops/v4/nhl-schedule.sh >"$slate.part"
        if ! grep -Fq "\"game_date\": \"$day\"" "$slate.part"; then
            echo "No games scheduled on $day"
            mv "$slate.part" "$slate"
            exit 0
        fi
        mv "$slate.part" "$slate"
        "$py" -B -m scripts.nhl_discipline_feed || echo "Optional discipline refresh unavailable" >&2
        "$py" -B -m scripts.nhl_expanded_inputs "$day" "$packet" <"$slate"
    fi
    target="$remote/daily/20261214/nhl-expanded-trial"
    rsync --ignore-existing -a "$packet" "docker-ubuntu:$target/"
    (cd "$dir/packets"; sha256sum "inputs-$day.json") | ssh -o BatchMode=yes docker-ubuntu "cd $target && sha256sum -c -"
else
    exit 2
fi
cd "$dir"
manifest="archive-$day-$1-$(date -u +%H%M%S).sha256"
find slates packets shots events discipline -type f \( -name '*.parquet' -o -name '????-??-??.json' -o -name 'inputs-*.json' \) -print0 |
    sort -z | xargs -0 -r sha256sum > "$manifest.part"
mv "$manifest.part" "$manifest"
rsync -a --ignore-existing --exclude='state.json' --exclude='*.part' slates packets shots events discipline "$manifest" "docker-ubuntu:$remote/research/expanded/"
ssh -o BatchMode=yes docker-ubuntu "cd $remote/research/expanded && sha256sum -c --quiet $manifest"
