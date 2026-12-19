"""Pregame estimates of the three routes to an NHL win, including all games."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.forecast_audit import simultaneous
from scripts.nhl_consensus_replay import checked, HASHES
from scripts.release_nhl import ARCHIVE
from scripts.train_hockey_v4 import scores

VARIANTS = ["single", "coin", "extra", "split", "pool"]


def load(root):
    baseline = pd.read_csv(checked(root / "research/online-01/nhl.csv.gz", ARCHIVE), parse_dates=["game_date"])
    games = pd.read_parquet(checked(root / "research/pregame-prices/games.parquet", HASHES["games"]))
    games["game_date"] = pd.to_datetime(games.game_date)
    data = baseline.merge(games, on=["game_id", "game_date", "home_team_id", "away_team_id"],
                          validate="one_to_one", how="left", suffixes=("", "_archive"))
    margin = data.home_score - data.away_score
    extra = data.period_ending != "REG"
    if (not data.period_ending.isin(["REG", "OT", "SO"]).all() or not (margin[extra].abs() == 1).all()
            or not ((margin > 0) == data.home_win).all() or margin.isna().any() or margin.eq(0).any()):
        raise ValueError("Ambiguous game or period ending")
    return data.set_index("game_id")


def signals(games, *, return_state=False):
    if not games.game_date.is_monotonic_increasing or games.index.has_duplicates:
        raise ValueError("Need unique games in chronological order")
    teams = pd.Index(pd.unique(pd.concat([games.home_team_id, games.away_team_id])))
    home, away = [teams.get_indexer(games[s + "_team_id"]) for s in ("home", "away")]
    # Regulation skill, regulation margin, OT and shootout skills, tendency to tie,
    # tendency to reach a shootout, total regulation scoring pace.
    state = np.zeros((len(teams), 7))
    output = np.empty((len(games), 9))
    years = games.year.to_numpy()
    ending = games.period_ending.to_numpy()
    y = games.home_win.to_numpy()
    margin = (games.home_score - games.away_score).to_numpy()
    total = (games.home_score + games.away_score).to_numpy()
    previous = None
    for ix in games.groupby("game_date", sort=False).indices.values():
        h, a = home[ix], away[ix]
        if previous is not None and years[ix[0]] != previous:
            state *= [.55, .55, .45, .35, .45, .35, .5]
        previous = years[ix[0]]
        if len(np.unique(np.r_[h, a])) != 2 * len(h):
            raise ValueError("A team appears twice on one date")
        differences = state[h] - state[a]
        pooled = state[h] + state[a]
        output[ix] = np.column_stack([differences[:, :4], pooled[:, 4:], differences[:, 4:6]])
        extra, so = ending[ix] != "REG", ending[ix] == "SO"
        shift = np.zeros((len(ix), 4))
        shift[:, 0] = .15 * (np.where(extra, .5, y[ix]) - expit(.15 + differences[:, 0]))
        shift[:, 1] = .035 * (np.clip(np.where(extra, 0, margin[ix]), -4, 4) - .24 - differences[:, 1])
        for j, mask in ((2, extra & ~so), (3, so)):
            shift[:, j] = .12 * mask * (y[ix] - expit(differences[:, j]))
        state[h, :4] += shift
        state[a, :4] -= shift
        for side in (h, a):
            state[side, 4] += .04 * (extra - .23 - state[side, 4])
            state[side, 5] += .08 * extra * (so - .33 - state[side, 5])
            state[side, 6] += .04 * (total[ix] - extra - 5.7 - state[side, 6])
    if return_state:
        return {str(int(k)): v.tolist() for k, v in zip(teams, state, strict=True)}
    return output


def design(games):
    z = logit(games.likelihood.to_numpy())
    x = signals(games)
    return np.column_stack([z, x[:, :4], x[:, 7:]])


def estimator():
    return make_pipeline(StandardScaler(), LogisticRegression(C=.02, max_iter=300))


def freeze(games):
    train = games.year < 2026
    matrix = design(games)
    model = estimator().fit(matrix[train], games.home_win.to_numpy()[train])
    scale, fit = model.steps[0][1], model.steps[1][1]
    weights = fit.coef_[0] / scale.scale_
    constant = fit.intercept_[0] - scale.mean_ @ weights
    np.testing.assert_allclose(expit(matrix @ weights + constant), model.predict_proba(matrix)[:, 1],
                               atol=1e-12, rtol=0)
    return {"weights": weights.tolist(), "constant": float(constant), "state": signals(games, return_state=True),
            "through": str(games.game_date.max().date()), "fit_through": str(games.game_date[train].max().date())}


def forecast(games):
    z = logit(games.likelihood.to_numpy())
    x = signals(games)
    winner = np.column_stack([z, x[:, :2], x[:, 7:]])
    late = np.column_stack([z, x[:, :4], x[:, 7:]])
    tie = np.column_stack([abs(z), abs(x[:, 1]), x[:, 4:7]])
    ending = games.period_ending.to_numpy()
    y = games.home_win.to_numpy()
    extra = ending != "REG"
    shootout = ending == "SO"
    predictions = games[["year", "game_date", "home_win", "likelihood"]].copy()
    for year in sorted(games.year.unique()):
        if year < 2018:
            continue
        test = (games.year == year).to_numpy()
        prior = (games.year < year).to_numpy()

        def fit(matrix, labels, mask=prior):
            train = mask & prior
            model = estimator()
            model.fit(matrix[train], labels[train])
            return model.predict_proba(matrix[test])[:, 1]

        prob_tie = fit(tie, extra)
        prob_so = fit(tie, shootout, extra)
        regulation = (1 - prob_tie) * fit(winner, y, ~extra)
        split = regulation + prob_tie * (
            (1 - prob_so) * fit(late, y, ending == "OT") + prob_so * fit(late, y, shootout)
        )
        predictions.loc[test, "single"] = fit(late, y)
        predictions.loc[test, "coin"] = regulation + prob_tie / 2
        predictions.loc[test, "extra"] = regulation + prob_tie * fit(late, y, extra)
        predictions.loc[test, "split"] = split
        predictions.loc[test, "pool"] = .5 * (split + games.likelihood.to_numpy()[test])
    return predictions[predictions.year >= 2018]


def run(root, dest):
    games = load(root)
    frame = forecast(games)
    if not ((frame[VARIANTS] > 0) & (frame[VARIANTS] < 1)).all().all():
        raise ValueError("Missing forecast")
    result = {}
    for label, a, b in [("screen", 2018, 2021), ("check", 2022, 2024), ("recent", 2025, 2026),
                        ("2025", 2025, 2025), ("2026", 2026, 2026)]:
        group = frame[frame.year.between(a, b)]
        stats = scores(group, ["likelihood", *VARIANTS])
        if label == "screen":
            base = stats["likelihood"]
            options = [k for k in VARIANTS if all(stats[k][m] < base[m] for m in ("log_loss", "brier"))
                       and stats[k]["correct"] >= base["correct"]]
            result["choice"] = min(options, key=lambda k: (-stats[k]["correct"], stats[k]["log_loss"], k),
                                   default="likelihood")
        result[label] = dict(scores=stats, intervals=simultaneous(group, "likelihood", VARIANTS))
        print(label, len(group), result["choice"],
              {k: (v['correct'], round(v['log_loss'], 6)) for k, v in stats.items()}, flush=True)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "single.json").write_text(json.dumps(freeze(games), sort_keys=True, allow_nan=False))
    frame.to_csv(dest / "predictions.csv.gz", compression={"method": "gzip", "mtime": 0})
    (dest / "metrics.json").write_text(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
