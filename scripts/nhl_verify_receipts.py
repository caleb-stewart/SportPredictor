"""Recalculate private NHL trial receipts from verified off-host backups."""
import hashlib
import json
import math
from pathlib import Path
import re

from scripts.nhl_combination_trial import BEGIN, DIGEST, NAMES, create
from scripts.nhl_consensus import aligned, stamp, start

DAILY = Path("daily/20261214")
TRIAL = DAILY / "nhl-combination-trial"


def verify_pick(daily, spec, pick, raw):
    if hashlib.sha256(raw).hexdigest() != pick["schedule"]:
        raise ValueError("Schedule digest changed")
    rows = json.loads(raw)
    matches = [r for r in rows if r["game_id"] == pick["game_id"]]
    if len(matches) != 1 or len(set(r["game_id"] for r in rows)) != len(rows):
        raise ValueError("Ambiguous archived schedule")
    game = matches[0]
    if game["league_id"] != 4 or start(game) < BEGIN or not aligned(pick, game):
        raise ValueError("Invalid fixture or deadline")
    expected = create(daily, game, spec, rows, stamp(pick["issued"]))
    if expected is None:
        raise ValueError("Forecast was ineligible")
    if pick["route"].startswith("fallback_") and expected["route"].startswith("fallback_"):
        # An input absent at issuance may now exist with a later timestamp.
        # The exception type can differ but fallback must still be required.
        expected["route"] = pick["route"]
    for key in ("pooled", "full"):
        if not math.isclose(pick[key], expected[key], abs_tol=1e-12, rel_tol=0):
            raise ValueError("Forecast probability changed")
    if any(pick[k] != value for k, value in expected.items() if k not in ("pooled", "full")):
        raise ValueError("Forecast provenance changed")


def verify(root, source, manifest):
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError("Unexpected combination specification")
    spec = json.loads(source)
    if tuple(spec["names"]) != NAMES:
        raise ValueError("Wrong trial members")
    entries = {}
    for line in manifest.splitlines():
        digest, file = line.split("  ", 1)
        path = Path(file)
        if path.parent == TRIAL:
            if path in entries:
                raise ValueError("Duplicate manifest path")
            entries[path] = digest

    def load(path):
        data = (root / path).read_bytes()
        if hashlib.sha256(data).hexdigest() != entries.get(path):
            raise ValueError(f"Not in verified backup or changed: {path.name}")
        return json.loads(data)

    routes = {}
    for path in entries:
        if not path.name.startswith("pick-"):
            continue
        pick = load(path)
        if (path.name != f"pick-{pick['game_id']}.json"
                or not re.fullmatch("[0-9a-f]{64}", pick["schedule"])):
            raise ValueError("Invalid receipt identity")
        raw = load(TRIAL / (pick["schedule"] + ".json"))["rows"].encode()
        verify_pick(root / DAILY, spec, pick, raw)
        route = pick["route"]
        routes[route] = routes.get(route, 0) + 1
    if not routes:
        raise ValueError("Missing trial receipts")
    return routes


if __name__ == "__main__":
    root = Path.home() / ".local/share/sportpredictor/v4"
    manifest = max((root / "backups").glob("????????T??????Z.sha256"))
    source = (root / "research/live-combination-01/combination.json").read_bytes()
    print(manifest.name, "reproduced NHL trial picks", verify(root, source, manifest.read_text()))
