"""Export V4 historical probabilities only. No database, network or live picks."""

import argparse
import datetime as dt
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.archive_hockey_v4 import atomic
from scripts.v4_daily import prior_results
from services.hockey_v4 import features, validated_goalies

FREEZE = dt.date(2026, 12, 14)
EXPERIMENT = FREEZE.strftime("%Y%m%d")
LEAGUES = {"whl": (1, "combined"), "nhl": (4, "blend")}
# Only deserialize these two locally trained, frozen artifacts.
TRUSTED = {
    "whl": "16da064093acdcddb3582e652c8245b0db70f1b2a829973ab1cf93350e33e0f4",
    "nhl": "4266db0ae26ad26ec0cf0e54c1855a31eb64f52be7d5141df81692c8e5a1d987",
}


def checked(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Replay source failed SHA-256 verification")
    return data


def archived_predictions(directory, games, name, hashes):
    """The original season replays fit weights only on seasons before each target."""
    tables = []
    for phase, years in (("development", range(2015, 2025)), ("evaluation", (2025, 2026))):
        path = directory / f"{phase}.csv"
        checked(path.read_bytes(), hashes[path.name])
        table = pd.read_csv(path, index_col="game_id", parse_dates=["game_date"])
        expected = games[games.year.isin(years)].set_index("game_id")
        if not table.index.is_unique or not table.index.equals(expected.index):
            raise ValueError("Replay games differ from the training archive")
        if not table[["year", "game_date", "home_win"]].equals(expected[["year", "game_date", "home_win"]]):
            raise ValueError("Replay labels or season boundaries differ")
        expected["probability"] = table[name]
        expected["phase"] = phase
        cutoffs = {year: games.loc[games.year < year, "game_date"].max().date().isoformat() for year in years}
        expected["trained"] = expected.year.map(cutoffs)
        tables.append(expected)
    return pd.concat(tables)


def optional_history(daily, games, *, asof=None):
    """Use cached, matched NHL updates only. Optional missing data leave ratings unchanged."""
    quality, records = {}, defaultdict(list)
    for path in sorted(daily.glob("quality-*.json")):
        info = json.loads(path.read_bytes())
        if asof is not None and dt.datetime.fromisoformat(info["retrieved"]) > asof:
            continue
        for key, value in info["quality"].items():
            quality[int(key)] = np.asarray(value, dtype=float)
    for path in (daily / "nhl").glob("*.json"):
        meta = json.loads(path.read_bytes())
        if asof is not None and dt.datetime.fromisoformat(meta["retrieved"]) > asof:
            continue
        raw = checked(gzip.decompress(path.with_suffix(".gz").read_bytes()), meta["sha256"])
        for row in json.loads(raw)["data"]:
            records[row["gameId"]].append(row)
    return quality, validated_goalies(records, games)


def recent_predictions(bundle, history, daily):
    # features snapshots a team's state before updating it with the game's outcome.
    league, name = bundle["league"], bundle["challenger"]
    if history.empty:
        return pd.DataFrame()
    if history.game_date.min().date() <= FREEZE or not history.year.eq(FREEZE.year).all():
        raise ValueError("Additional games outside the frozen model season")
    quality, goalies = optional_history(daily, history) if league == "nhl" else ({}, {})
    frame = features(
        pd.concat([bundle["games"], history], ignore_index=True), league,
        {**bundle["quality"], **quality}, {**bundle["goalies"], **goalies},
    )
    rows = history.set_index("game_id").copy()
    rows["probability"] = bundle["models"][name].predict_proba(frame.loc[rows.index, bundle["columns"][name]])[:, 1]
    rows["phase"] = "frozen"
    rows["trained"] = FREEZE.isoformat()
    return rows


def export_league(root, daily, rows, league, today):
    league_id, name = LEAGUES[league]
    directory = root / "models" / EXPERIMENT / league
    hashes = {file: digest for digest, file in (
        line.split() for line in (directory / "sha256.txt").read_text().splitlines()
    )}
    path = directory / "private.joblib"
    checked(path.read_bytes(), TRUSTED[league])
    bundle = joblib.load(path)
    games = bundle["games"]
    if (bundle["league"], bundle["challenger"], bundle["through"]) != (league, name, str(FREEZE)):
        raise ValueError("Unexpected V4 experiment")
    if games.game_date.max().date() > FREEZE or not games.league_id.eq(league_id).all():
        raise ValueError("Invalid archive date or league")
    old = archived_predictions(directory, games, name, hashes)
    boundary = min(today + dt.timedelta(days=1), dt.date(FREEZE.year + 1, 7, 1))
    history, _ = prior_results(rows, league, FREEZE, boundary)
    new = recent_predictions(bundle, history, daily)
    result = pd.concat([old, new], verify_integrity=True)
    if not result.probability.between(0, 1).all():
        raise ValueError("Invalid V4 probabilities")
    output = {}
    for game in result.itertuples():
        date = str(game.game_date.date())
        if game.trained >= date or game.home_goal_count == game.away_goal_count:
            raise ValueError("Invalid training boundary or undecided game")
        output[str(game.Index)] = {
            "date": date, "home": int(game.home_team_id), "away": int(game.away_team_id),
            "home_goals": int(game.home_goal_count), "away_goals": int(game.away_goal_count),
            "home_probability": float(game.probability), "trained": game.trained, "phase": game.phase,
        }
    print(league, name, len(old), "season replay,", len(new), "after freeze")
    return output


def publish(path, data):
    raw = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    if path.exists():
        previous = gzip.decompress(path.read_bytes())
        if previous == raw:
            print("Already current")
            return
        old = json.loads(previous)
        for league in LEAGUES:
            if old[league].keys() - data[league].keys():
                raise ValueError("Replay coverage would shrink. Review the source before replacing.")
        # Keep the previous snapshot outside the serving path for recovery.
        backup = path.parent / "archive" / (hashlib.sha256(previous).hexdigest() + ".json.gz")
        backup.parent.mkdir(exist_ok=True)
        if not backup.exists():
            atomic(backup, gzip.compress(previous, compresslevel=3, mtime=0))
    atomic(path, gzip.compress(raw, compresslevel=3, mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    daily = args.root / "daily" / EXPERIMENT
    latest = json.loads((daily / "latest.json").read_bytes())
    digest = latest["schedule"]
    raw = gzip.decompress((daily / "schedules" / f"{digest}.json.gz").read_bytes())
    rows = json.loads(checked(raw, digest))
    today = dt.datetime.fromisoformat(latest["asof"]).date()
    data = {league: export_league(args.root, daily, rows, league, today) for league in LEAGUES}
    publish(args.output, {"version": "v4-20261214", **data})


if __name__ == "__main__":
    main()
