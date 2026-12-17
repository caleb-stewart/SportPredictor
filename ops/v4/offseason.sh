#!/usr/bin/env bash
# Run once on archive completion, or reproduce a named frozen pilot under the same code.
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")/../.." && pwd -P)
root="$HOME/.local/share/sportpredictor/v4"
daily="$root/daily/20261214"
study=offseason
module=scripts.offseason_replay
if [[ ${1:-} == skater-value ]]; then
    study=skater-value
    module=scripts.skater_value_replay
    shift
elif [[ ${1:-} == development ]]; then
    study=development
    module=scripts.development_replay
    shift
elif [[ ${1:-} == earlier ]]; then
    study=earlier-study
    module=scripts.earlier_replay
    shift
elif [[ ${1:-} == strength && $# == 1 ]]; then
    study=strength
    module=scripts.strength_replay
    shift
fi
target=final
extra=()
if [[ $# == 1 && $1 == pilot ]]; then
    target=pilot
    extra=(--inputs "/data/daily/20261214/$study/pilot-inputs.json")
elif [[ $# != 0 || ( $study != strength && ! -f "$daily/history/complete.json" ) || ( $study == earlier-study && ! -f "$daily/earlier/complete.json" ) ]]; then
    echo "Expected finished archive or explicit pilot" >&2
    exit 1
fi
dest="$daily/$study/$target"
exec 7>"$root/.offseason.lock"
flock -w 120 7
if [[ -e "$dest/report.json" ]]; then exit 0; fi
mkdir -p "$daily/$study"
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
    --entrypoint python "$(cat "$release/IMAGE")" -m "$module" /data /out/result "${extra[@]}"
printf '{"commit":"%s"}\n' "$(cat "$release/COMMIT")" > "$tmp/result/release.json"
mv -T "$tmp/result" "$dest"
