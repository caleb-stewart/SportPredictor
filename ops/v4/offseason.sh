#!/usr/bin/env bash
# Run once on archive completion, or reproduce a named frozen pilot under the same code.
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")/../.." && pwd -P)
root="$HOME/.local/share/sportpredictor/v4"
daily="$root/daily/20261214"
target=final
extra=()
if [[ $# == 1 && $1 == pilot ]]; then
    target=pilot
    extra=(--inputs /data/daily/20261214/offseason/pilot-inputs.json)
elif [[ $# != 0 || ! -f "$daily/history/complete.json" ]]; then
    echo "Expected finished archive or explicit pilot" >&2
    exit 1
fi
dest="$daily/offseason/$target"
exec 7>"$root/.offseason.lock"
flock -w 120 7
if [[ -e "$dest/report.json" ]]; then exit 0; fi
mkdir -p "$daily/offseason"
tmp=$(mktemp -d "$root/.offseason-XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
sudo -n docker run --rm --user "$(id -u):$(id -g)" --network none \
    --memory=2g --cpus=1 --read-only --cap-drop ALL --security-opt no-new-privileges \
    --tmpfs /tmp:rw,nosuid,nodev,size=128m -w /worker \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$release:/worker:ro" -v "$root/models:/data/models:ro" -v "$root/baseline:/data/baseline:ro" \
    -v "$root/manifest-20261216.sha256:/data/manifest-20261216.sha256:ro" \
    -v "$daily:/data/daily/20261214:ro" -v "$tmp:/out" \
    --entrypoint python "$(cat "$release/IMAGE")" -m scripts.offseason_replay /data /out/result "${extra[@]}"
printf '{"commit":"%s"}\n' "$(cat "$release/COMMIT")" > "$tmp/result/release.json"
mv -T "$tmp/result" "$dest"
