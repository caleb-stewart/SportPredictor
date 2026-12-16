"""Season-by-season private replays against exact archived V4 picks."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.compare_hockey_history import paired_interval
from scripts.train_hockey_v4 import scores
from scripts.v4_review import model_digest
from services.hockey_season import SEASON, TRIPS, season_features
from services.hockey_v4 import BASE, NET, SPECIAL, XG, features
from services.trainer import build_base_estimator


def groups(league):
    base = BASE + (SPECIAL if league == "whl" else XG + NET)
    return {"season": base + SEASON, "schedule": base + TRIPS, "both": base + SEASON + TRIPS}


def fit(frame, cols):
    model = build_base_estimator().set_params(clf__C=0.08)
    return model.fit(frame[cols], frame.home_win)


def replay(frame, reference, candidates):
    out = []
    for year, rows in reference.groupby("year"):
        train = frame[frame.year < year]
        test = frame.loc[rows.index]
        if (
            train.empty
            or train.game_date.max() >= test.game_date.min()
            or not test[["year", "game_date", "home_win"]].equals(rows[["year", "game_date", "home_win"]])
        ):
            raise ValueError("Invalid replay split or game mismatch")
        result = rows.copy()
        for name, cols in candidates.items():
            result[name] = fit(train, cols).predict_proba(test[cols])[:, 1]
        out.append(result)
    return pd.concat(out)


def select(dev):
    base = dev["v4"]
    eligible = [
        k
        for k, v in dev.items()
        if k != "v4"
        and v["accuracy"] >= base["accuracy"]
        and v["brier"] < base["brier"]
        and v["log_loss"] < base["log_loss"]
    ]
    return min(eligible, key=lambda k: (dev[k]["log_loss"], k), default=None)


def run(model_dir, dest):
    path = model_dir / "private.joblib"
    digest = model_digest(model_dir)
    if not digest or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Invalid V4 bundle")
    bundle = joblib.load(path)
    games = bundle["games"]
    league = bundle["league"]
    frame = (
        games.set_index("game_id")[["year", "game_date", "home_win"]]
        .join(features(games, league, bundle["quality"], bundle["goalies"]))
        .join(season_features(games))
    )
    if not np.isfinite(frame.drop(columns="game_date")).all().all():
        raise ValueError("Incomplete replay")
    candidates = groups(league)

    def split(name):
        rows = pd.read_csv(model_dir / f"{name}.csv", parse_dates=["game_date"], index_col="game_id")
        rows = rows[["year", "game_date", "home_win", bundle["challenger"]]].rename(
            columns={bundle["challenger"]: "v4"}
        )
        if not rows.index.is_unique or set(rows.index) != set(frame.index[frame.year.isin(rows.year)]):
            raise ValueError("Incomplete reference")
        return replay(frame, rows, candidates)

    labels = ["v4", *candidates]
    dev = split("development")
    if set(dev.year) != set(range(2015, 2025)):
        raise ValueError("Expected ten development seasons")
    development = scores(dev, labels)
    chosen = select(development)
    test = split("evaluation")
    if set(test.year) != {2025, 2026}:
        raise ValueError("Unexpected evaluation seasons")
    result = {
        "league": league,
        "through": bundle["through"],
        "v4_sha256": digest,
        "selected": chosen,
        "development": development,
        "evaluation": scores(test, labels),
        "seasons": {str(y): scores(rows, labels) for y, rows in test.groupby("year")},
        "paired": {k: paired_interval(test, "v4", k) for k in candidates},
        "credit": "NHL and MoneyPuck.com" if league == "nhl" else "HockeyTech",
    }
    dest.mkdir(parents=True, exist_ok=False)
    dev.to_csv(dest / "development.csv")
    test.to_csv(dest / "evaluation.csv")
    (dest / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    # Freeze the same experiment in both leagues. Preserve the independent
    # development decision, including a league where no candidate qualified.
    name = "season"
    cols = candidates[name]
    fitted = fit(frame, cols)
    scale = fitted["scaler"]
    coef = fitted["clf"].coef_[0] / scale.scale_
    intercept = float(fitted["clf"].intercept_[0] - coef @ scale.mean_)
    np.testing.assert_allclose(
        1 / (1 + np.exp(-(frame[cols].values @ coef + intercept))),
        fitted.predict_proba(frame[cols])[:, 1],
        rtol=1e-10,
    )
    spec = {
        "league": league,
        "through": bundle["through"],
        "v4_sha256": digest,
        "name": name,
        "development_selected": chosen == name,
        "weights": dict(zip(cols, coef.tolist(), strict=True)),
        "intercept": intercept,
    }
    (dest / "candidate.json").write_text(json.dumps(spec, sort_keys=True, allow_nan=False))
    print(league, chosen)
    for name in labels:
        print(
            name,
            *(
                tuple(round(r[name][k], 5) for k in ["accuracy", "log_loss", "brier"])
                for r in (development, result["evaluation"])
            ),
            result["paired"].get(name),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.model_dir, args.dest)
