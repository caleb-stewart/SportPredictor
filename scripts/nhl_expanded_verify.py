"""Recompute every expanded pick from the verified backup and compare staged inputs."""
import json
import math
from pathlib import Path
import re

from scripts import nhl_expanded_trial as trial
from scripts.nhl_consensus import aligned, stamp
from scripts.nhl_refresh_trial import digest
from scripts.nhl_verify_receipts import DAILY

FOLDER = DAILY/"nhl-expanded-trial"


def check_packet(raw, original, slate):
    packet = json.loads(raw)
    if raw != original or digest(slate) != packet["schedule"]:
        raise ValueError("Input packet or research slate changed")
    rows = [g for g in json.loads(slate) if g["game_date"] == packet["day"]]
    if not rows or len(rows) != len(packet["games"]) or len({r["game_id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete input slate")
    for game in rows:
        item = packet["games"][str(game["game_id"])]
        if (game["league_id"] != 4 or game["provider_final"] or game["provider_pending_final"]
                or any(game[k+"_goal_count"] is not None for k in ("home", "away"))
                or not aligned(dict(item, issued=packet["issued"]), game)
                or packet["through"] >= game["game_date"]
                or any(c["through"] > packet["through"] for c in packet["coverage"].values())
                or not all(math.isfinite(v) for v in item["values"].values())):
            raise ValueError("Invalid staged input")
    return len(rows)


def check_pick(root, spec, mix, pick, raw):
    if digest(raw) != pick["schedule"]:
        raise ValueError("Pregame schedule changed")
    rows = json.loads(raw)
    matches = [g for g in rows if g["game_id"] == pick["game_id"]]
    if len(matches) != 1 or matches[0]["league_id"] != 4 or not aligned(pick, matches[0]):
        raise ValueError("Fixture mismatch")
    expected = trial.create(root/DAILY, root/FOLDER, matches[0], spec, mix, stamp(pick["issued"]))
    if not expected:
        raise ValueError("Could not reproduce eligible pregame forecast")
    # Missing upstream records can now exist with a later issuance time.
    if pick["route"].startswith("fallback_") and expected["route"] == pick["route"]:
        expected["evidence"]["reason"] = pick["evidence"]["reason"]
    for key in trial.METHODS:
        if not math.isclose(expected[key], pick[key], abs_tol=1e-12, rel_tol=0):
            raise ValueError("Prediction changed")
    if (set(pick) != set(expected) | {"schedule"}
            or any(pick[k] != v for k, v in expected.items() if k not in trial.METHODS)):
        raise ValueError("Forecast provenance changed")


def verify(root, manifest):
    research = root/"research"
    source = (research/"live-combination-01/combination.json").read_bytes()
    weights = (research/"disagreement-01/metrics.json").read_bytes()
    if digest(source) != trial.nine.DIGEST or digest(weights) != trial.WEIGHTS:
        raise ValueError("Wrong forecast versions")
    spec, mix = json.loads(source), json.loads(weights)
    entries = {}
    for line in manifest.splitlines():
        match, name = line.split("  ", 1)
        path = Path(name)
        if path.parent == FOLDER:
            if path in entries:
                raise ValueError("Repeated backup entry")
            entries[path] = match

    def load(path):
        data = (root/path).read_bytes()
        if entries.get(path) != digest(data):
            raise ValueError("Absent from verified evidence or changed")
        return data

    count = 0
    routes = {}
    for path in entries:
        m = re.fullmatch(r"inputs-(\d{4}-\d{2}-\d{2})\.json", path.name)
        if m:
            raw = load(path)
            if json.loads(raw)["day"] != m[1]:
                raise ValueError("Wrong day")
            original = (research/"expanded/packets"/path.name).read_bytes()
            slate = (research/"expanded/slates"/(m[1]+".json")).read_bytes()
            count += check_packet(raw, original, slate)
        elif path.name.startswith("pick-"):
            pick = json.loads(load(path))
            if (path.name != f"pick-{pick['game_id']}.json"
                    or not re.fullmatch("[0-9a-f]{64}", pick["schedule"])):
                raise ValueError("Invalid forecast identity")
            if "inputs" in pick["evidence"]:
                packet = load(FOLDER/f"inputs-{pick['game_date']}.json")
                if digest(packet) != pick["evidence"]["inputs"]:
                    raise ValueError("Wrong input packet")
            raw = json.loads(load(FOLDER/(pick["schedule"]+".json")))["rows"].encode()
            check_pick(root, spec, mix, pick, raw)
            routes[pick["route"]] = routes.get(pick["route"], 0)+1
    if not count:
        raise ValueError("Missing expanded trial inputs")
    return dict(inputs=count, routes=routes)


if __name__ == "__main__":
    root = Path.home()/".local/share/sportpredictor/v4"
    manifest = max((root/"backups").glob("????????T??????Z.sha256"))
    print(manifest.name, "verified expanded NHL trial", verify(root, manifest.read_text()))
