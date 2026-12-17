"""Cheap local check before a single late roster attempt. Standard library only."""

import datetime as dt
import json
import sys
from pathlib import Path


def candidates(daily, dest, now):
    cooldowns = daily / "cooldowns.json"
    waits = json.loads(cooldowns.read_bytes()) if cooldowns.exists() else {}
    for path in sorted(dest.glob("*-*.json")):
        league = path.name.split("-")[0]
        if league not in {"nhl", "whl"} or waits.get(league, 0) > now.timestamp():
            continue
        if any((daily / key / path.name).exists() for key in ("comparisons", "late-attempts")):
            continue
        pick = json.loads(path.read_bytes())
        start = dt.datetime.fromisoformat(pick["scheduled"])
        if not 90 <= (start - now).total_seconds() <= 150:
            continue
        if (
            path.stem != f"{pick['league']}-{pick['game_id']}"
            or dt.datetime.fromisoformat(pick["issued"]) > now
        ):
            continue
        latest = max((daily / "lineups" / path.stem).glob("*.json"), default=None)
        if latest:
            observed = dt.datetime.fromisoformat(json.loads(latest.read_bytes())["observed"])
            if (now - observed).total_seconds() < 90:
                continue
        yield path.stem


def reserve(daily, dest, now):
    attempts = daily / "late-attempts"
    for key in candidates(daily, dest, now):
        attempts.mkdir(parents=True, exist_ok=True)
        try:
            with (attempts / f"{key}.json").open("x") as f:
                json.dump({"requested": now.isoformat(), "key": key}, f)
        except FileExistsError:
            continue
        yield key


if __name__ == "__main__":
    print(" ".join(reserve(Path(sys.argv[1]), Path(sys.argv[2]), dt.datetime.now(dt.UTC))))
