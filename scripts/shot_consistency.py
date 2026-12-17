"""Bounded offline sensitivity checks for inconsistent team and goalie shot reports."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.offseason_replay import metrics, validate_games, verify
from scripts.train_hockey_v4 import estimate
from services.hockey_v4 import features
from services.offseason import checked_roster

METHODS = ["reference", "raise_to_goalies", "skip_disputed"]


def disputed(game, box, league):
    lineup, reason = checked_roster(game, box, league)
    if reason != "shots" and not lineup:
        return reason, None
    gaps = []
    for side, rival in (("home", "away"), ("away", "home")):
        faced = sum(p["shots"] for p in box[rival]["goalies"])
        reported = getattr(game, side + "_shots_on_goal_total")
        gaps.append(max(0, int(faced - reported)))
    return reason, tuple(gaps) if any(gaps) else None


def audit(games, daily, league, hashes):
    flags = {}
    counts = Counter()
    season_counts = Counter()
    targets = games[games.year >= 2023]
    if set(map(str, targets.game_id)) != set(hashes):
        raise ValueError("Incomplete archive")
    for g in targets.itertuples():
        files = [
            p
            for kind in ("history", "players")
            if (p := daily / kind / league / f"{g.game_id}.json").exists()
        ]
        if len(files) != 1:
            raise ValueError("Expected one box per game")
        raw = files[0].read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes[str(g.game_id)]:
            raise ValueError("Changed game box")
        reason, gaps = disputed(g, json.loads(raw), league)
        counts[reason] += 1
        if gaps:
            flags[g.game_id] = gaps
            season_counts[g.year] += 1
    return flags, {"coverage": dict(counts), "by_year": dict(season_counts), "gaps": flags}


def shots(games, flags, league):
    """Replay just the two shot features, preserving all other V4 observations."""
    ratings = defaultdict(lambda: np.zeros((3, 2)))
    values = []
    year = None
    for g in games.itertuples():
        if year != g.year:
            for rating in ratings.values():
                rating *= [0.5, 0.15 if league == "whl" else 0.5]
            year = g.year
        h, a = ratings[g.home_team_id], ratings[g.away_team_id]
        edge = h - a
        values.append(edge)
        home, away = flags.get(g.game_id, (0, 0))
        margin = g.home_shots_on_goal_total - g.away_shots_on_goal_total
        observed = np.clip([margin, margin + home - away, margin], -22, 22) - 1.5
        step = (observed[:, None] - edge) * [0.055, 0.10]
        if home or away:
            step[2] = 0
        h += step
        a -= step
    return np.stack(values)


def sensitivity(games, bundle, flags, reference):
    league = bundle["league"]
    model = bundle["challenger"]
    cols = bundle["columns"][model]
    x = features(games, league, bundle["quality"], bundle["goalies"])[cols]
    shot_cols = ["shots", "recent_shots"]
    paths = shots(games, flags, league)
    np.testing.assert_allclose(paths[:, 0, :], x[shot_cols], rtol=0, atol=1e-10)
    data = games.set_index("game_id")[["year", "game_date", "home_win"]]
    predictions = []
    for year in (2025, 2026):
        train = data[data.year < year]
        test = data[data.year == year].copy()
        if train.game_date.max() >= test.game_date.min():
            raise ValueError("Invalid cutoff")
        fitted = estimate(model).fit(x.loc[train.index], train.home_win)
        for i, name in enumerate(METHODS):
            values = x.loc[test.index].copy()
            values[shot_cols] = paths[games.year == year, i, :]
            test[name] = fitted.predict_proba(values)[:, 1]
        predictions.append(test)
    results = pd.concat(predictions)
    if not results[data.columns].equals(reference[data.columns]):
        raise ValueError("Mismatched games")
    np.testing.assert_allclose(results.reference, reference[model], atol=1e-10, rtol=0)
    return results


def summary(frame):
    report = metrics(frame, METHODS)
    for name in METHODS[1:]:
        shift = (frame[name] - frame.reference).abs()
        report["scores"][name].update(
            max_change=float(shift.max()),
            mean_change=float(shift.mean()),
            flips=int((frame[name].ge(0.5) != frame.reference.ge(0.5)).sum()),
        )
    return report


def run(root, dest):
    original = verify(root)
    daily = root / "daily/20261214"
    source = json.loads((daily / "development/final/inputs.json").read_bytes())
    if original != source["baseline"]:
        raise ValueError("Wrong baseline")
    dest.mkdir(parents=True, exist_ok=False)
    report = {}
    for league in ("whl", "nhl"):
        directory = root / "models/20261214" / league
        bundle = joblib.load(directory / "private.joblib")
        games = bundle["games"]
        validate_games(games)
        flags, checks = audit(games, daily, league, source["boxes"][league])
        ref = pd.read_csv(directory / "evaluation.csv", index_col="game_id", parse_dates=["game_date"])
        rows = sensitivity(games, bundle, flags, ref)
        recent = rows[rows.year == 2026]
        report[league] = {
            "audit": checks,
            "all": summary(rows),
            "current": summary(recent),
            "strong_home": summary(recent[recent.reference >= 0.7]),
            "credit": "WHL, HockeyTech" if league == "whl" else "NHL and MoneyPuck.com",
        }
        rows.to_csv(dest / f"{league}.csv.gz", compression={"method": "gzip", "mtime": 0})
        print(
            league,
            checks["by_year"],
            {
                k: (s["correct"], s.get("flips"), s.get("max_change"))
                for k, s in report[league]["all"]["scores"].items()
            },
            flush=True,
        )
    for key, obj in (("report", report), ("inputs", source)):
        (dest / f"{key}.json").write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest)
