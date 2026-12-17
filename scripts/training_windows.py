"""Hold pregame features fixed and vary the seasons used for logistic estimation."""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.forecast_audit import KEYS, simultaneous
from scripts.offseason_replay import validate_games, verify
from scripts.season_replay import groups, select
from scripts.strength_replay import specification
from scripts.train_hockey_v4 import scores
from services.hockey_season import season_features
from services.hockey_v4 import features
from services.schedule_strength import adjusted
from services.trainer import build_base_estimator

WINDOWS = ("all", "six", "three", "decay")


def window(train, year, name):
    age = year - train.year
    if name not in WINDOWS or train.empty or age.min() < 1:
        raise ValueError("Invalid training window")
    limit = {"six": 6, "three": 3}.get(name)
    rows = train[age <= limit] if limit else train
    if rows.empty or (limit and rows.year.nunique() != limit):
        raise ValueError("Missing prior season")
    weights = np.exp2(-(age.to_numpy() - 1) / 3) if name == "decay" else np.ones(len(rows))
    # Hold the ratio of total data weight to the L2 penalty constant.
    return rows, weights * (len(train) / weights.sum())


def predict(frame, columns, years, regularization):
    output = []
    for year in years:
        train, test = frame[frame.year < year], frame[frame.year == year]
        if train.empty or test.empty or train.game_date.max() >= test.game_date.min():
            raise ValueError("Invalid season boundary")
        result = test[KEYS].copy()
        for name in WINDOWS:
            rows, weight = window(train, year, name)
            model = build_base_estimator().set_params(clf__C=regularization)
            model.fit(rows[columns], rows.home_win, scaler__sample_weight=weight, clf__sample_weight=weight)
            result[name] = model.predict_proba(test[columns])[:, 1]
        output.append(result)
    return pd.concat(output)


def compare(data):
    labels = ["v4", *WINDOWS]
    return {
        "scores": scores(data, labels),
        "vs_all": simultaneous(data, "all", WINDOWS[1:]),
        "vs_v4": simultaneous(data, "v4", WINDOWS),
        "years": {str(y): scores(s, labels) for y, s in data.groupby("year")},
    }


def run(root, dest):
    manifest = verify(root)
    dest.mkdir(parents=True, exist_ok=False)
    report = {}
    for league in ("whl", "nhl"):
        model = root / "models/20261214" / league
        bundle = joblib.load(model / "private.joblib")
        games = bundle["games"]
        validate_games(games)
        frame = games.set_index("game_id")[KEYS].join(
            features(games, league, bundle["quality"], bundle["goalies"])
        )
        specs = specification(league)
        if league == "whl":
            frame = frame.join(season_features(games))
            target, columns, c = "season", groups(league)["season"], 0.08
        else:
            frame = frame.join(adjusted(games))
            target, columns, c = "linked", specs["linked"], 1.0
        if not frame.index.is_unique or not np.isfinite(frame.drop(columns="game_date")).all().all():
            raise ValueError("Invalid inputs")
        report[league] = {"credit": "WHL, HockeyTech" if league == "whl" else "NHL and MoneyPuck.com"}
        for kind, cols, penalty in (("team", specs["team"], 1.0), (target, columns, c)):
            study = report[league][kind] = {}
            for split, years in (("development", range(2015, 2025)), ("evaluation", (2025, 2026))):
                reference = pd.read_csv(
                    model / f"{split}.csv", index_col="game_id", parse_dates=["game_date"]
                )
                data = predict(frame, cols, years, penalty)
                if not data[KEYS].equals(reference[KEYS]):
                    raise ValueError("Mismatched games")
                if kind == "team":
                    np.testing.assert_allclose(data["all"], reference.combined, rtol=0, atol=1e-10)
                data["v4"] = reference[bundle["challenger"]]
                study[split] = compare(data)
                if split == "development":
                    screen = study[split]["scores"]
                    study["qualified_vs_all"] = select(
                        {"v4": screen["all"], **{n: screen[n] for n in WINDOWS[1:]}}
                    )
                data.to_csv(
                    dest / f"{league}-{kind}-{split}.csv.gz", compression={"method": "gzip", "mtime": 0}
                )
                print(
                    league,
                    kind,
                    split,
                    study["qualified_vs_all"],
                    {n: s["correct"] for n, s in study[split]["scores"].items()},
                    flush=True,
                )
    for key, obj in (("inputs", manifest), ("report", report)):
        (dest / f"{key}.json").write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest)
