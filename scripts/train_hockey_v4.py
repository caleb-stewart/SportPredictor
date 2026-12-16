"""Compare fixed candidate sets and freeze private models. Never publish picks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier

from scripts.compare_hockey_history import load_games, paired_interval
from services.hockey_v4 import BASE, FORM, NET, SPECIAL, XG, features, goalie_history, shot_quality
from services.trainer import build_base_estimator, compute_metrics


def candidates(league):
    groups = {"baseline": BASE, "form": BASE + FORM}
    if league == "nhl":
        groups.update(goalie=BASE + NET, quality=BASE + XG, quality_goalie=BASE + XG + NET)
        all_features = BASE + FORM + XG + NET
    else:
        groups["special"] = BASE + SPECIAL
        all_features = BASE + FORM + SPECIAL
    return {**groups, "combined": all_features, "blend": all_features}


def estimate(name):
    if name != "blend":
        return build_base_estimator()
    trees = HistGradientBoostingClassifier(
        max_iter=80,
        max_depth=2,
        learning_rate=0.055,
        min_samples_leaf=120,
        l2_regularization=5,
        random_state=42,
        early_stopping=False,
    )
    return VotingClassifier(
        [("logistic", build_base_estimator()), ("trees", trees)], weights=[2, 1], voting="soft"
    )


def replay(frame, groups, years):
    out = []
    for year in years:
        train = frame[frame.year < year]
        test = frame[frame.year == year]
        if train.empty or test.empty or train.game_date.max() >= test.game_date.min():
            raise ValueError("Incomplete season or invalid training boundary")
        result = test[["year", "game_date", "home_win"]].copy()
        for name, cols in groups.items():
            model = estimate(name).fit(train[cols], train.home_win)
            result[name] = model.predict_proba(test[cols])[:, 1]
        out.append(result)
    return pd.concat(out)


def scores(picks, groups):
    table = {}
    for name in groups:
        p = picks[name]
        hit = p.ge(0.5) == picks.home_win
        confident = (p >= 0.60) | (p <= 0.40)
        table[name] = {
            **compute_metrics(picks.home_win.to_numpy(), p.to_numpy()).as_dict(),
            "correct": int(hit.sum()),
            "games": len(hit),
            "selected": int(confident.sum()),
            "selected_correct": int(hit[confident].sum()),
        }
    return table


def select_challenger(dev):
    return min(
        (name for name in dev if name != "baseline"),
        key=lambda name: (-dev[name]["accuracy"], dev[name]["log_loss"], dev[name]["brier"]),
    )


def train(root, through, league, dest):
    _, games = load_games(root / "baseline", league)
    if (games.game_date > pd.Timestamp(through)).any():
        raise ValueError("Baseline includes games beyond the freeze date")
    snapshot = root / "snapshots" / through
    xg, net = {}, {}
    if league == "nhl":
        xg = shot_quality(snapshot / "moneypuck.csv.gz", games)
        net = goalie_history(snapshot, games)
        print("NHL inputs", len(games), len(xg), len(net), flush=True)
        if min(len(xg), len(net)) < len(games) * 0.90:
            raise ValueError("Optional data coverage below research floor")
    inputs = features(games, league, xg, net)
    frame = games.set_index("game_id")[["year", "game_date", "home_win"]].join(inputs, validate="one_to_one")
    if frame.isna().any().any():
        raise ValueError("Incomplete feature matrix")
    groups = candidates(league)
    development = replay(frame, groups, range(2015, 2025))
    dev = scores(development, groups)
    winner = select_challenger(dev)
    test = replay(frame, groups, [2025, 2026])
    previous = pd.read_csv(root / "baseline" / f"{league}-picks.csv", index_col="game_id")
    np.testing.assert_allclose(test.baseline, previous.loc[test.index, "ratings_long"], rtol=0, atol=1e-10)
    result = {
        "league": league,
        "through": through,
        "training_games": len(frame),
        "features": groups,
        "xg_games": len(xg),
        "goalie_games": len(net),
        "challenger": winner,
        "development": dev,
        "evaluation": scores(test, groups),
        "by_season": {str(year): scores(data, groups) for year, data in test.groupby("year")},
        "paired": paired_interval(test, "baseline", winner),
        "credit": "MoneyPuck.com NHL expected goals" if league == "nhl" else "HockeyTech",
    }
    dest.mkdir(parents=True, exist_ok=False)
    development.to_csv(dest / "development.csv")
    test.to_csv(dest / "evaluation.csv")
    (dest / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    models = {
        name: estimate(name).fit(frame[cols], frame.home_win)
        for name, cols in groups.items()
        if name in ("baseline", winner)
    }
    joblib.dump(
        {
            "league": league,
            "through": through,
            "challenger": winner,
            "models": models,
            "columns": groups,
            "games": games,
            "quality": xg,
            "goalies": net,
        },
        dest / "private.joblib",
        compress=3,
    )
    files = sorted(dest.iterdir())
    (dest / "sha256.txt").write_text(
        "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files)
    )
    print(league, winner, result["evaluation"][winner], result["paired"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--through", required=True)
    parser.add_argument("--league", required=True, choices=["nhl", "whl"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    train(args.root, args.through, args.league, args.output)


if __name__ == "__main__":
    main()
