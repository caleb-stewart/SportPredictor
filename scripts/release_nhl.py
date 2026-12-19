"""Build a versioned NHL website release from verified replays and first forecasts."""
import argparse
import datetime as dt
import gzip
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.archive_hockey_v4 import atomic
from scripts.export_final_replays import (
    EXPERIMENT, FREEZE, TRUSTED, archived_predictions, checked, optional_history,
)
from scripts.preview_hockey import END, SPEC, aligned, nhl_components
from scripts.v4_daily import prior_results
from services.hockey_v4 import features
from services.online_hockey import MEMBERS, likelihood_state, likelihood_weights

VERSION = "v4.1-adaptive-20261214"
ARCHIVE = "d15822e3b9a03d5b53e7e2cca237a6804d8626b06910c64c5573ae73221a4f4b"


def update_probabilities(frame, initial):
    """Use the same daily updates as the prospective worker."""
    state = initial
    result = pd.Series(index=frame.index, dtype=float)
    for day, group in frame.groupby("game_date", sort=False):
        result.loc[group.index] = group[MEMBERS].to_numpy() @ likelihood_weights(state, day)
        state = likelihood_state(group, state)
    return result


def backfill(directory, daily, rows, archive, spec, today):
    checked((directory / "private.joblib").read_bytes(), TRUSTED["nhl"])
    bundle = joblib.load(directory / "private.joblib")
    checked(archive.read_bytes(), ARCHIVE)
    reference = pd.read_csv(archive, index_col="game_id", parse_dates=["game_date"])
    hashes = {file: digest for digest, file in (
        line.split() for line in (directory / "sha256.txt").read_text().splitlines()
    )}
    old = archived_predictions(directory, bundle["games"], "blend", hashes)
    cols = ["game_date", "year", "home_win", "home_team_id", "away_team_id"]
    pd.testing.assert_frame_equal(old[cols], reference[cols])
    np.testing.assert_allclose(old.probability, reference.v4, atol=1e-10, rtol=0)
    old["probability"] = reference.likelihood
    history, _ = prior_results(rows, "nhl", FREEZE, min(today + dt.timedelta(days=1), END))
    if not history.empty:
        games = pd.concat([bundle["games"], history], ignore_index=True)
        quality, goalies = optional_history(daily, history)
        inputs = features(games, "nhl", {**bundle["quality"], **quality}, {**bundle["goalies"], **goalies})
        recent = history.set_index("game_id").copy()
        inputs = inputs.loc[recent.index].copy()
        inputs["v4"] = bundle["models"]["blend"].predict_proba(inputs[bundle["columns"]["blend"]])[:, 1]
        components = nhl_components(inputs, games, None, spec)
        recent["probability"] = update_probabilities(
            recent[["game_date", "home_win"]].join(components[MEMBERS]), spec["initial"]
        )
        recent["trained"] = str(FREEZE)
        recent["phase"] = "frozen"
        old = pd.concat([old, recent], verify_integrity=True)
    # Document the latest outcome used by the adaptive weights as well as the base models.
    dates = sorted(old.game_date.unique())
    prior = {right: str(pd.Timestamp(left).date()) for left, right in zip(dates, dates[1:])}
    result = {}
    for g in old.itertuples():
        trained = max(g.trained, prior.get(g.game_date, g.trained))
        date = str(g.game_date.date())
        if trained >= date or not 0 < g.probability < 1 or g.home_goal_count == g.away_goal_count:
            raise ValueError("Invalid replay")
        result[str(g.Index)] = {
            "date": date, "home": int(g.home_team_id), "away": int(g.away_team_id),
            "home_goals": int(g.home_goal_count), "away_goals": int(g.away_goal_count),
            "trained": trained, "phase": g.phase, "home_probability": float(g.probability),
        }
    return result


def first_picks(folder, rows):
    picks = {}
    for game in rows:
        if game["league_id"] != 4 or not game["scheduled_time_utc"]:
            continue
        path = folder / f"nhl-{game['game_id']}.json"
        if not path.exists():
            continue
        record = json.loads(path.read_bytes())
        if (not aligned(record, game) or record["model"] != TRUSTED["nhl"] or record["spec"] != SPEC
                or "likelihood" not in record["probabilities"]):
            continue
        p = record["probabilities"]["likelihood"]
        if not 0 < p < 1:
            raise ValueError("Invalid first forecast")
        picks[str(game["game_id"])] = {
            **{k: record[k] for k in ("game_date", "home_team_id", "away_team_id", "scheduled_time_utc",
                                      "issued", "features_through")},
            "home_probability": p,
        }
    return picks


def build(root, sources, output):
    daily = root / "daily" / EXPERIMENT
    latest = json.loads((daily / "latest.json").read_bytes())
    digest = latest["schedule"]
    now = dt.datetime.now(dt.UTC)
    if not 0 <= (now - dt.datetime.fromisoformat(latest["asof"])).total_seconds() <= 1800:
        raise ValueError("Stale schedule")
    rows = json.loads(checked(gzip.decompress((daily / "schedules" / f"{digest}.json.gz").read_bytes()), digest))
    spec = json.loads(checked((sources / "nhl-spec.json").read_bytes(), SPEC))
    replays = backfill(root / "models" / EXPERIMENT / "nhl", daily, rows, sources / "nhl.csv.gz", spec, now.date())
    output.mkdir(parents=True, exist_ok=True)
    path = output / (VERSION + ".json.gz")
    previous = json.loads(gzip.decompress(path.read_bytes())) if path.exists() else {}
    if previous.get("replays", {}).keys() - replays.keys():
        raise ValueError("Refusing to shrink replay coverage")
    picks = previous.get("picks", {})
    for key, row in first_picks(daily / "online-picks", rows).items():
        if picks.setdefault(key, row) != row:
            raise ValueError("First forecast changed")
    data = dict(schema=1, league="nhl", version=VERSION, label="V4.1 Adaptive", method="likelihood",
                generated=now.isoformat(), picks=picks, replays=replays)
    atomic(path, gzip.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode(),
                               compresslevel=3, mtime=0))
    print(VERSION, len(replays), "replays and", len(picks), "pregame forecasts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "sources", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    build(args.root, args.sources, args.output)
