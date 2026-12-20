"""Forecast first goalie facing a shot independently of the game winner."""
import argparse
import os
from itertools import takewhile
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, log_softmax

from scripts.nhl_ice_time import evaluate, summarize_predictions
from scripts.nhl_regulation import design, estimator, load
from scripts.nhl_shot_context import FILES, boxes
from scripts.nhl_shot_talent import PLAYERS, contributions, histories


class Choices:
    def __init__(self, n):
        self.x = np.zeros((2*n, 21, 12))
        self.ids = np.full((2*n, 21), -1, dtype=int)
        self.probabilities = np.zeros((2*n, 21))
        self.frequency = np.zeros((2*n, 21))
        self.skill = np.zeros((2*n, 21))

    def record(self, i, side, previous, date, effects):
        pos = 2*i + side
        starts = [g[1][0][0] for g in reversed(previous)]
        days = [(date - g[2]).days for g in reversed(previous)]
        consecutive = days[0] == 1
        # Zero always represents a previously unseen starter, including unknown IDs.
        for j, player in enumerate(dict.fromkeys([p for p in starts if p] + [0])):
            last = starts.index(player) if player else None
            gap = min(days[last], 30) if last is not None else 30
            run = sum(1 for _ in takewhile(lambda k: k == player, starts))
            short, medium, long = [starts[:k].count(player) / len(starts[:k]) for k in (3, 10, 20)]
            self.ids[pos, j] = player
            self.skill[pos, j] = effects.get(player, 0.)
            self.frequency[pos, j] = medium * (.25 if consecutive and player == starts[0] else 1)
            self.x[pos, j] = [not player, short, medium, long, run / 5, gap / 10,
                              gap == 1, gap == 2, last == 0, consecutive * medium,
                              (1-side) * medium, self.skill[pos, j] * 10]


def conditional(x, available, target):
    def objective(beta):
        logits = np.where(available, x @ beta, -np.inf)
        value = -log_softmax(logits, axis=1)[target].sum() + beta @ beta
        error = softmax(logits, axis=1)
        error[target] -= 1
        return value, np.einsum("ij,ijk->k", error, x) + 2*beta

    fit = minimize(objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 250, "ftol": 1e-10})
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def project(choices, years, observed):
    valid = choices.ids[:, 0] >= 0
    verified = valid & (observed > 0)
    width = int((choices.ids >= 0).sum(axis=1).max())
    ids = choices.ids[:, :width]
    x = choices.x[:, :width]
    match = ids == observed[:, None]
    target = np.where(match.any(axis=1), match.argmax(axis=1), (ids == 0).argmax(axis=1))
    values = np.zeros((len(years), 2))
    ready = np.zeros(len(years), bool)
    audit = {}
    picks = np.full(len(years), -1, dtype=int)
    for year in sorted(set(years)):
        train = (years < year) & verified
        test = np.flatnonzero((years == year) & valid)
        if train.sum() < 500 or not len(test):
            continue
        beta = conditional(x[train], ids[train] >= 0, (np.arange(train.sum()), target[train]))
        probs = softmax(np.where(ids[test] >= 0, x[test] @ beta, -np.inf), axis=1)
        best = probs.argmax(axis=1)
        usual = choices.frequency[test].argmax(axis=1)
        values[test, 0] = (probs * choices.skill[test, :width]).sum(axis=1)
        values[test, 1] = choices.skill[test, best]
        choices.probabilities[test, :width] = probs
        picks[test] = ids[test, best]
        ready[test] = True
        audit[int(year)] = dict(starts=int(verified[test].sum()),
                                learned=int((verified[test] & match[test, best]).sum()),
                                rule=int((verified[test] & match[test, usual]).sum()),
                                new=int((verified[test] & ~match[test].any(axis=1)).sum()))
    choices.picks = picks
    return values[::2] - values[1::2], ready[::2] & ready[1::2], audit


def goalie_forecasts(games, players, *, fixture_dates=None):
    choices = Choices(len(games))
    def record(i, side, previous, date, effects):
        actual = fixture_dates.get(games.index[i], date)
        choices.record(i, side, previous, actual, effects)

    original, enough = histories(games, players, choices.record if fixture_dates is None else record)
    # Use shot records for labels only after saving the full pregame design.
    goalies = players.xs(1, level="role").reset_index().drop_duplicates(["game", "home"])
    observed = np.zeros(2*len(games), dtype=int)
    indices = games.index.get_indexer(goalies.game)
    if (indices < 0).any():
        raise ValueError("Unmatched player box")
    observed[2*indices + (~goalies.home).astype(int)] = goalies.player
    years = games.year.to_numpy()
    projected, ready, audit = project(choices, np.repeat(years, 2), observed)
    eligible = enough & ready
    return choices, projected, eligible, original, audit, observed


def forecast(games, players):
    _, projected, eligible, original, audit, _ = goalie_forecasts(games, players)
    years = games.year.to_numpy()
    corrections = dict(weighted=projected[:, :1], top=projected[:, 1:])
    frame = evaluate(games.copy(), corrections, eligible)
    matrix = design(games)
    joint = dict(learned=projected[:, :1], fixed=original["rotation"])
    for name, feature in joint.items():
        model_input = np.hstack([matrix, feature])
        p = games.likelihood.to_numpy().copy()
        for year in sorted(set(years)):
            train = (years < year) & eligible
            test = (years == year) & eligible
            if train.sum() >= 500 and test.any():
                fit = estimator().fit(model_input[train], games.home_win.to_numpy()[train])
                p[test] = fit.predict_proba(model_input[test])[:, 1]
        frame[name] = p
    return frame, [*corrections, *joint], eligible, audit


def run(root, dest):
    games = load(root)
    players, audit = boxes(root, games, contributions, PLAYERS)
    frame, names, enough, starts = forecast(games, players)
    print(starts, flush=True)
    summarize_predictions(frame, names, enough, dict(files=FILES, audit=audit, starters=starts), dest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
