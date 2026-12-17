"""Use previous seasons to learn which measures of game performance predict winners."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.forecast_audit import KEYS
from scripts.offseason_replay import verify
from scripts.rating_lab import analyze, load, save, variants
from services.hockey_ratings import alternative
from services.hockey_season import season_features
from services.schedule_strength import adjusted


def targets(bundle):
    g = bundle["games"].set_index("game_id")
    gd = g.home_goal_count - g.away_goal_count
    sd = g.home_shots_on_goal_total - g.away_shots_on_goal_total
    out = pd.DataFrame(
        {
            "win": g.home_win,
            "goals": gd.clip(-4, 4),
            "shots": sd.clip(-22, 22),
            "convincing": np.sign(gd) * np.minimum(abs(gd), 2) ** 2,
            "points": np.sign(gd) * np.where(abs(gd) == 1, 0.5, 1.0),
        }
    )
    if bundle["league"] == "nhl":
        for i, k in enumerate(("quality", "even")):
            out[k] = pd.Series({game_id: xg[i] for game_id, xg in bundle["quality"].items()})
    return out


def forecast_targets(x, y, year):
    # Every second-stage training row is a forecast made using earlier seasons.
    if not x.index.equals(y.index):
        raise ValueError("Outcomes out of order")
    train = x.year < year
    test = x.year == year
    if not test.any() or not train.any() or x.loc[train, "game_date"].max() >= x.loc[test, "game_date"].min():
        raise ValueError("Overlapping targets")
    z = x.drop(columns=["year", "game_date"])
    if set(z.columns).intersection(y.columns) or "home_win" in z:
        raise ValueError("Label in inputs")
    result = pd.DataFrame(index=z.index[test])
    for names in (["win", "goals", "shots", "convincing", "points"], ["quality", "even"]):
        if names[0] not in y:
            continue
        use = train & y[names].notna().all(axis=1)
        if use.sum() < 100:
            raise ValueError("Insufficient earlier labels")
        model = make_pipeline(StandardScaler(), Ridge(alpha=200))
        result[names] = model.fit(z.loc[use], y.loc[use, names]).predict(z.loc[test])
    return result


def modes(league):
    cols = {
        "points": ["points"],
        "convincing": ["convincing"],
        "margin": ["goals"],
        "activity": ["goals", "shots"],
        "joint": ["win", "goals", "shots", "convincing"],
    }
    if league == "nhl":
        cols.update(
            quality=["quality", "even"],
            process=["goals", "quality", "even"],
            joint_quality=["win", "goals", "shots", "quality", "even"],
        )
    return cols


def predictions(frame, labels, cols, league):
    if set(cols).intersection(KEYS):
        raise ValueError("Outcome or date as rating")
    x = frame[["year", "game_date"]].join(frame[cols].add_prefix("pregame_"))
    oof = pd.concat([forecast_targets(x, labels, y) for y in range(2011, 2027)])
    meta = frame.loc[oof.index, KEYS]
    folds = []
    for year in range(2015, 2027):
        past = meta[meta.year < year]
        test = meta[meta.year == year]
        result = pd.DataFrame(index=test.index)
        for name, inputs in modes(league).items():
            estimator = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000))
            estimator.fit(oof.loc[past.index, inputs], past.home_win)
            result[name] = estimator.predict_proba(oof.loc[test.index, inputs])[:, 1]
        folds.append(result)
    return pd.concat(folds)


def run(root, dest):
    manifest = verify(root)
    dest.mkdir(parents=True, exist_ok=False)
    report = {}
    for league in ("nhl", "whl"):
        bundle, frame, ref = load(root, league)
        games = bundle["games"]
        labels = targets(bundle)
        frame = frame.join(adjusted(games)).join(alternative(games)).join(season_features(games))
        data = ref[KEYS + ["v4"]].copy()
        for name in ["single", "linked", "replace_slow_win" if league == "nhl" else "season"]:
            result = predictions(frame, labels, variants(league)[name], league)
            if not result.index.equals(data.index):
                raise ValueError("Mismatched games")
            data = data.join(result.add_prefix(name + "_target_"))
        report[league] = analyze(data)
        report[league]["credit"] = "NHL and MoneyPuck.com" if league == "nhl" else "WHL, HockeyTech"
        data.to_csv(dest / f"{league}.csv.gz", compression={"method": "gzip", "mtime": 0})
        print(league, len(data), report[league]["choice"], flush=True)
    save(dest, manifest, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest)
