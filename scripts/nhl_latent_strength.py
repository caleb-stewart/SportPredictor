"""Separate team chance generation and shot conversion before each NHL game."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.nhl_disagreement import MODELS
from scripts.nhl_forward_extension import KEYS
from scripts.nhl_home_special_teams import sources
from scripts.nhl_ice_time import evaluate, summarize_predictions
from scripts.nhl_shot_context import boxes
from services.trainer import build_base_estimator


def totals(x, value):
    data = pd.DataFrame(dict(quality=value, residual=x.goal-value, variance=value*(1-value)), index=x.index)
    return data.groupby([x.game_id, x.isHomeTeam]).sum().unstack(fill_value=0.)


class Filter:
    def __init__(self, size, prior, drift):
        self.mean = np.zeros(size)
        self.initial = prior*np.eye(size)
        self.cov = self.initial.copy()
        self.drift = drift

    def reset(self):
        self.mean *= .5
        self.cov = .25*self.cov + .75*self.initial

    def predict(self, attack, defense):
        return self.mean[attack] - self.mean[defense]

    def observe(self, attack, defense, margin, noise):
        cross = self.cov[:, attack] - self.cov[:, defense]
        innovation = cross[attack] - cross[defense] + np.diag(noise)
        gain = np.linalg.solve(innovation, cross.T).T
        self.mean += gain @ (margin-self.predict(attack, defense))
        self.cov -= gain @ cross.T
        self.cov = (self.cov+self.cov.T)*.5
        for side in (attack, defense):
            self.cov[side, side] += self.drift


def design(games, history, drift):
    if games.index.has_duplicates or not games.game_date.is_monotonic_increasing or history.index.has_duplicates:
        raise ValueError("Expected unique chronological fixtures")
    teams = pd.Index(pd.unique(pd.concat([games.home_team_id, games.away_team_id])))
    n = len(teams)
    home, away = [teams.get_indexer(games[s + "_team_id"]) for s in ("home", "away")]
    prior, counts = np.zeros(n), np.zeros(n)
    filters = [Filter(2*n, v, drift) for v in (.09, .04)]
    valid = games.index.isin(history.index)
    values = history.reindex(games.index)
    xg, residual, variance = [values[name][[1, 0]].to_numpy() for name in ("quality", "residual", "variance")]
    if not all(np.isfinite(array[valid]).all() for array in (xg, residual, variance)):
        raise ValueError("Invalid shot record")
    ready = np.zeros(len(games), bool)
    rest = np.zeros((len(games), 2))
    result = np.zeros((len(games), 2, 5))
    previous = None
    for date, ix in games.groupby("game_date", sort=False).indices.items():
        year = games.year.iloc[ix[0]]
        if previous != year:
            for state in filters:
                state.reset()
            league = np.array([280., 260.])
            samples = 100
        previous = year
        h, a = home[ix], away[ix]
        if len(np.unique(np.r_[h, a])) != 2*len(h):
            raise ValueError("Ambiguous game date")
        ready[ix] = (counts[h] >= 5) & (counts[a] >= 5)
        rh, ra = [date.toordinal()-prior[t] for t in (h, a)]
        rest[ix] = np.column_stack([np.minimum(rh, 5)-np.minimum(ra, 5),
                                    (rh == 1).astype(float)-(ra == 1)])
        prior[np.r_[h, a]] = date.toordinal()
        for j, state in enumerate(filters):
            attack = state.mean[h]-state.mean[a]
            prevention = state.mean[n+h]-state.mean[n+a]
            difference = attack+prevention
            precision = state.cov.diagonal()
            uncertainty = precision[h]+precision[h+n]-precision[a]-precision[a+n]
            pace = state.predict(h, n+a)+state.predict(a, n+h)
            result[ix, j] = np.column_stack([attack, prevention, uncertainty, difference*pace,
                                             difference*np.abs(difference)])
        take = ix[valid[ix]]
        if not len(take):
            continue
        attack, defense = np.r_[home[take], away[take]], n+np.r_[away[take], home[take]]
        filters[0].observe(attack, defense, (xg[take]-league/samples).T.ravel(), np.ones(len(attack)))
        filters[1].observe(attack, defense, residual[take].T.ravel(), np.maximum(1., variance[take].T.ravel()))
        league += xg[take].sum(axis=0)
        samples += len(take)
        counts[attack] += 1
    return result, rest, ready


def predict(games, history):
    slow, rest, ready = design(games, history, .0004)
    fast, _, _ = design(games, history, .0025)
    both = np.concatenate([slow, fast], axis=2)
    inputs = dict(quality=both[:, 0], finishing=both[:, 1], slow=slow.reshape(len(games), -1),
                  fast=fast.reshape(len(games), -1), joint=both.reshape(len(games), -1))
    out = evaluate(games[KEYS].copy(), inputs, ready)
    x = np.hstack([inputs["joint"], rest])
    out["standalone"] = out.likelihood
    for year in sorted(games.year.unique()):
        train = (games.year < year).to_numpy() & ready
        test = (games.year == year).to_numpy() & ready
        if train.sum() >= 500 and test.any():
            model = build_base_estimator().fit(x[train], games.home_win.to_numpy()[train])
            out.loc[test, "standalone"] = model.predict_proba(x[test])[:, 1]
    return out, [*inputs, "standalone"], ready


def run(root, dest):
    games = sources(root)
    history, audit = boxes(root, games, totals)
    out, names, ready = predict(games, history)
    votes = games[MODELS].ge(.5)
    same = (votes.all(axis=1) | ~votes.any(axis=1)) & games.year.ge(2025)
    base = out.likelihood.ge(.5).eq(out.home_win)
    report = dict(boxes=len(history), audit=audit, changes={})
    for name in names:
        hit = out[name].ge(.5).eq(out.home_win)
        report["changes"][name] = dict(fixed=int((same & ~base & hit).sum()), lost=int((same & base & ~hit).sum()))
    summarize_predictions(out, names, ready, report, dest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
