#!/usr/bin/env bash
# Pull private evidence from Home Lab. Never delete files on either host.
set -euo pipefail
umask 077
root="$HOME/.local/share/sportpredictor/v4"
mkdir -p "$root/backups"
cd "$root"
exec 9>".backup.lock"
flock -n 9 || exit 0
stamp=$(date -u +%Y%m%dT%H%M%SZ)
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
export RSYNC_RSH='ssh -o BatchMode=yes -o ConnectTimeout=10'
ssh -o BatchMode=yes -o ConnectTimeout=10 docker-ubuntu '
    set -eu
    cd "$HOME/.local/share/sportpredictor/v4"
    exec 9<.worker.lock
    flock -s -w 180 9
    find daily shadow -type f \( -name "*.json.gz" -o -name "*.gz" -o -name "*.json" \) \
        ! -name latest.json ! -name cooldowns.json ! -name "????-??-??.json" -print0 |
        sort -z | xargs -0 -r sha256sum
' > "$tmp"
test -s "$tmp"
# Never replace previously verified evidence with a changed server file.
rsync -a --ignore-existing --exclude='*.part' --exclude='tmp*' --exclude='writer.lock' \
    docker-ubuntu:.local/share/sportpredictor/v4/{shadow,daily} "$root/"
rsync -a --checksum --include='*/' --include='latest.json' --include='????-??-??.json' --include='cooldowns.json' \
    --exclude='*' docker-ubuntu:.local/share/sportpredictor/v4/daily/ daily/
sha256sum --check --quiet manifest-20261216.sha256
sha256sum --check --quiet "$tmp"
mv "$tmp" "backups/$stamp.sha256"
echo "$stamp verified $(wc -l <"backups/$stamp.sha256") private files and original baseline"
