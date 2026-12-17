"""Run fixed candidate sets in expanding seasons with paired controls."""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from scripts.forecast_audit import KEYS, simultaneous
from scripts.offseason_replay import validate_games, verify
from scripts.season_replay import groups
from scripts.strength_replay import specification
from scripts.train_hockey_v4 import candidates, estimate, scores
from services.hockey_ratings import DYNAMIC, HOME, MEAN, PAIR, TREND, alternative
from services.hockey_season import season_features
from services.hockey_v4 import features
from services.schedule_strength import adjusted

PERIODS = {"screen": (2015, 2021), "check": (2022, 2024), "recent": (2025, 2026)}


def load(root, league):
    model = root / "models/20261214" / league
    bundle = joblib.load(model / "private.joblib")
    games = bundle["games"]
    validate_games(games)
    frame = games.set_index("game_id")[KEYS].join(
        features(games, league, bundle["quality"], bundle["goalies"])
    )
    ref = pd.concat(
        [
            pd.read_csv(model / f"{split}.csv", index_col="game_id", parse_dates=["game_date"])
            for split in ("development", "evaluation")
        ]
    )
    if not ref[KEYS].equals(frame.loc[frame.year >= 2015, KEYS]):
        raise ValueError("Mismatched game IDs or outcomes")
    ref["v4"] = ref[bundle["challenger"]]
    return bundle, frame, ref


def variants(league):
    full = candidates(league)["combined"]
    no = full[1:]
    linked = specification(league)["linked"]
    plans = {
        "single": full,
        "no_elo": no,
        "elo_fit": ["elo"],
        "trees": full,
        "trees_no_elo": no,
        "linked": linked,
        "season": groups(league)["season"],
        "pair": full + PAIR,
        "linked_pair": linked + PAIR,
        "trend": full + TREND,
        "means": full + MEAN,
        "momentum": full + TREND + MEAN,
    }
    for feature in DYNAMIC:
        plans[feature] = [feature]
        if feature != "standard_win":
            plans["replace_" + feature] = no + [feature]
    return plans


def fit_predict(name, train, test, cols):
    if name.startswith("trees"):
        estimator = estimate("blend").estimators[1][1]
    else:
        estimator = estimate(name)
        if name == "season":
            estimator.set_params(clf__C=0.08)
    return estimator.fit(train[cols], train.home_win).predict_proba(test[cols])[:, 1]


def replay(frame, ref, plans, fit=fit_predict):
    if not frame.index.is_unique or not np.isfinite(frame.drop(columns="game_date")).all().all():
        raise ValueError("Invalid feature table")
    output = []
    for year in range(2015, 2027):
        train = frame[frame.year < year]
        test = frame[frame.year == year]
        if train.empty or test.empty or train.game_date.max() >= test.game_date.min():
            raise ValueError("Training cutoff")
        data = test[KEYS].copy()
        for name, cols in plans.items():
            if set(cols).intersection(KEYS) or len(set(cols)) != len(cols):
                raise ValueError("Unexpected features")
            data[name] = fit(name, train, test, cols)
        output.append(data)
    out = pd.concat(output)
    if not out[KEYS].equals(ref[KEYS]):
        raise ValueError("Mismatched reference")
    out["v4"] = ref.v4
    return out


def choose(table):
    base = table["v4"]
    eligible = [
        k
        for k, s in table.items()
        if k != "v4"
        and s["correct"] >= base["correct"]
        and s["log_loss"] < base["log_loss"]
        and s["brier"] < base["brier"]
    ]
    return min(eligible, key=lambda k: (-table[k]["correct"], table[k]["log_loss"], k), default="v4")


def analyze(data):
    labels = [k for k in data if k not in KEYS]
    if not ((data[labels] > 0) & (data[labels] < 1)).all().all():
        raise ValueError("Invalid forecasts")
    report = {"years": {str(y): scores(s, labels) for y, s in data.groupby("year")}}
    for period, (a, b) in PERIODS.items():
        sample = data[data.year.between(a, b)]
        stats = scores(sample, labels)
        for name in labels:
            changed = sample[name].ge(0.5) != sample.v4.ge(0.5)
            gained = (changed & sample[name].ge(0.5).eq(sample.home_win)).sum()
            stats[name].update(gained=int(gained), lost=int(changed.sum() - gained))
        if period == "screen":
            report["choice"] = choose(stats)
        report[period] = {
            "scores": stats,
            "intervals": simultaneous(sample, "v4", [k for k in labels if k != "v4"]),
        }
    return report


def save(dest, manifest, report):
    for key, obj in [("inputs", manifest), ("report", report)]:
        (dest / f"{key}.json").write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False))


def run(root, dest):
    manifest = verify(root)
    dest.mkdir(parents=True, exist_ok=False)
    report = {}
    for league in ("nhl", "whl"):
        bundle, frame, ref = load(root, league)
        games = bundle["games"]
        frame = frame.join(alternative(games)).join(adjusted(games)).join(season_features(games))
        data = replay(frame, ref, variants(league))
        data["blend"] = (2 * data.single + data.trees) / 3
        data["blend_no_elo"] = (2 * data.no_elo + data.trees_no_elo) / 3
        data["elo_raw"] = expit(frame.loc[data.index, "elo"] * np.log(10) / 400 + HOME)
        np.testing.assert_allclose(data.single, ref.combined, rtol=0, atol=1e-10)
        np.testing.assert_allclose(data.blend, ref.blend, rtol=0, atol=1e-10)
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
