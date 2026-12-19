"""Record and grade a frozen penalty adjustment without calling any provider."""
import json
import math
import os
from pathlib import Path
import sys

from scripts.nhl_consensus import END
from scripts.nhl_period_trial import confirmed, run
from services.nhl_discipline import summarize
from services.nhl_penalty_ratings import advance, features

DIGEST = "a9b5e18aae4414f546421074e92a8b588857ec74857efe0c11225eec5028e0d7"


def compact(raw):
    # Keep team totals only. Ignore raw player names, incomplete boxes and future events.
    rows = json.loads(raw)
    for row in rows:
        if confirmed(row):
            try:
                row["counts"] = summarize(row, by_type=True)
            except (TypeError, KeyError, ValueError):
                row["counts"] = None
        for key in ("penalties", "home_code", "away_code"):
            row.pop(key, None)
    return json.dumps(rows, sort_keys=True, allow_nan=False).encode()


def update(spec, rows, target):
    cutoff = spec["through"]
    if not cutoff < target < END or spec["state"]["year"] != 2026:
        raise ValueError("Invalid season or cutoff")
    seen = set()
    for row in sorted(rows, key=lambda x: (x["game_date"], x["game_id"])):
        day = row["game_date"]
        if not cutoff < day < target or not confirmed(row) or row["counts"] is None:
            continue
        home, away = row["home_team_id"], row["away_team_id"]
        for team in (home, away):
            if (day, team) in seen:
                raise ValueError("Ambiguous schedule")
            seen.add((day, team))
        advance(spec["state"], home, away, row["counts"])
        spec["through"] = day


def predict(spec, row, base):
    if not 0 < base < 1 or not spec["through"] < row["game_date"]:
        raise ValueError("Invalid pregame inputs")
    x, ready = features(spec["state"], row["home_team_id"], row["away_team_id"])
    if not ready:
        return base
    offset = sum(v*w for v, w in zip(x, spec["weights"], strict=True))
    return 1 / (1 + math.exp(-(math.log(base/(1-base)) + offset)))


if __name__ == "__main__":
    os.umask(0o077)
    run(Path.home() / ".local/share/sportpredictor/v4/daily/20261214",
        compact(sys.stdin.buffer.read()), Path("spec.json").read_bytes(),
        directory="nhl-penalty-trial", method="penalty", model_id="penalty-joint-1",
        spec_hash=DIGEST, update=update, predictor=predict)
