"""Research goal forecasts from opponent-adjusted attack and defensive ratings."""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import skellam
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.forecast_audit import KEYS, simultaneous
from scripts.offseason_replay import validate_games, verify
from scripts.season_replay import select
from scripts.train_hockey_v4 import candidates, scores
from services.hockey_v4 import features
from services.schedule_strength import Ratings
from services.trainer import build_base_estimator

RATES = ["goals", "shots", "four_plus"]
MODELS = ["control", "margin", "poisson", "pool"]


def matchups(games, fixtures=None):
    """Infer each offense against the other defense with separate latent team states."""
    pending = None
    if fixtures is not None:
        if (
            games.empty
            or fixtures.empty
            or fixtures.game_date.nunique() != 1
            or games.game_date.max() >= fixtures.game_date.min()
            or not fixtures.year.eq(games.year.iloc[-1]).all()
        ):
            raise ValueError("Fixtures must follow previous dates in this season")
        pending = fixtures.game_date.min()
        games = pd.concat(
            [games, fixtures[["game_id", "year", "game_date", "home_team_id", "away_team_id"]]],
            ignore_index=True,
        )
    if games.game_id.duplicated().any() or not games.game_date.is_monotonic_increasing:
        raise ValueError("Unordered or repeated games")
    teams = pd.unique(pd.concat([games.home_team_id, games.away_team_id]))
    idx = {t: i for i, t in enumerate(teams)}
    size = len(teams)
    state = Ratings(2 * size)
    home, away = (games[c + "_team_id"].map(idx).to_numpy() for c in ("home", "away"))
    years = games.year.to_numpy()
    targets = []
    for side, g0, s0 in [("home", 3.125, 30.75), ("away", 2.875, 29.25)]:
        goals = games[side + "_goal_count"].to_numpy()
        shots = games[side + "_shots_on_goal_total"].to_numpy()
        targets.append(np.column_stack([goals - g0, shots - s0, (goals >= 4) - 0.35]))
    previous = None
    result = np.empty((len(games), 6))
    for day, ix in games.groupby("game_date", sort=False).indices.items():
        year = years[ix[0]]
        attack = np.r_[home[ix], away[ix]]
        defense = size + np.r_[away[ix], home[ix]]
        if len(np.unique(attack)) != len(attack) or not np.all(years[ix] == year):
            raise ValueError("Ambiguous game date")
        if previous is not None and year != previous:
            state.offseason()
        previous = year
        result[ix] = np.hstack(np.split(state.predict(attack, defense), 2))
        if day == pending:
            continue
        observed = np.vstack([v[ix] for v in targets])
        state.update(attack, defense, observed)
    return pd.DataFrame(
        result, index=games.game_id, columns=[s + "_" + k for s in ("home", "away") for k in RATES]
    )


def win_probability(home, away):
    # Tied draws share half the mass, even though actual games always have a winner.
    return skellam.sf(0, home, away) + 0.5 * skellam.pmf(0, home, away)


def design(frame, cols, side):
    sign = 1 if side == "home" else -1
    x = frame[cols].to_numpy() * sign
    strength = frame[[side + "_" + k for k in RATES]].to_numpy()
    return np.column_stack([np.full(len(frame), sign), x, strength])


def fit_goals(train, cols):
    sides = ("home", "away")
    features = np.vstack([design(train, cols, s) for s in sides])
    goals = np.concatenate([train[s + "_goal_count"] for s in sides])
    fitted = make_pipeline(StandardScaler(), PoissonRegressor(alpha=0.05, max_iter=500, tol=1e-8)).fit(
        features, goals
    )
    return fitted


def freeze(frame, cols):
    model = fit_goals(frame, cols)
    scaler, fit = model.steps[0][1], model.steps[1][1]
    w = fit.coef_ / scaler.scale_
    b = float(fit.intercept_ - scaler.mean_ @ w)
    for s in ("home", "away"):
        x = design(frame, cols, s)
        np.testing.assert_allclose(np.exp(b + x @ w), model.predict(x), atol=1e-10, rtol=0)
    return {"columns": cols, "weights": w.tolist(), "intercept": b}


def predict(frame, cols, year):
    train = frame[frame.year < year]
    test = frame[frame.year == year]
    if train.empty or test.empty or train.game_date.max() >= test.game_date.min():
        raise ValueError("Invalid training cutoff")
    result = test[KEYS].copy()
    for name, variables in [("control", cols), ("margin", cols + ["delta_" + k for k in RATES])]:
        model = build_base_estimator().fit(train[variables], train.home_win)
        result[name] = model.predict_proba(test[variables])[:, 1]
    fitted = fit_goals(train, cols)
    for s in ("home", "away"):
        result[s + "_rate"] = fitted.predict(design(test, cols, s))
    result["poisson"] = win_probability(result.home_rate, result.away_rate)
    result["pool"] = (result.poisson + result.control) / 2
    if not ((result[MODELS] > 0) & (result[MODELS] < 1)).all().all():
        raise ValueError("Invalid probability")
    return result


def run(root, dest):
    manifest = verify(root)
    dest.mkdir(parents=True, exist_ok=False)
    report = {}
    for league in ("whl", "nhl"):
        model = root / "models/20261214" / league
        bundle = joblib.load(model / "private.joblib")
        games = bundle["games"]
        validate_games(games)
        frame = (
            games.set_index("game_id")[KEYS + ["home_goal_count", "away_goal_count"]]
            .join(features(games, league, bundle["quality"], bundle["goalies"]))
            .join(matchups(games))
        )
        for key in RATES:
            frame["delta_" + key] = frame["home_" + key] - frame["away_" + key]
        if not np.isfinite(frame.drop(columns="game_date")).all().all():
            raise ValueError("Incomplete features")
        study = report[league] = {"credit": "WHL, HockeyTech" if league == "whl" else "NHL and MoneyPuck.com"}
        for split, years in (("development", range(2015, 2025)), ("evaluation", (2025, 2026))):
            ref = pd.read_csv(model / f"{split}.csv", index_col="game_id", parse_dates=["game_date"])
            data = pd.concat([predict(frame, candidates(league)["combined"], y) for y in years])
            if not data[KEYS].equals(ref[KEYS]):
                raise ValueError("Mismatched targets")
            np.testing.assert_allclose(data.control, ref.combined, rtol=0, atol=1e-10)
            data["v4"] = ref[bundle["challenger"]]
            names = ["v4", *MODELS]
            summary = study[split] = {
                "scores": scores(data, names),
                "vs_v4": simultaneous(data, "v4", MODELS),
                "vs_control": simultaneous(data, "control", MODELS[1:]),
                "years": {str(y): scores(d, names) for y, d in data.groupby("year")},
            }
            if split == "development":
                study["qualified"] = select({k: summary["scores"][k] for k in ["v4", *MODELS[1:]]})
            data.to_csv(dest / f"{league}-{split}.csv.gz", compression={"method": "gzip", "mtime": 0})
            print(
                league,
                split,
                study["qualified"],
                {k: a["correct"] for k, a in summary["scores"].items()},
                flush=True,
            )
        if league == "whl" and study["qualified"] == "pool" and bundle["challenger"] == "combined":
            spec = {
                "league": league,
                "through": bundle["through"],
                "v4": manifest[f"models/20261214/{league}/private.joblib"],
                **freeze(frame, candidates(league)["combined"]),
            }
            (dest / "whl-spec.json").write_text(json.dumps(spec, sort_keys=True, allow_nan=False))
    for key, obj in (("inputs", manifest), ("report", report)):
        (dest / f"{key}.json").write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest)
