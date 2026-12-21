"""Detect team changes from prior NHL forecast errors and compare fixed-history estimates."""
import argparse
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

from scripts import nhl_evidence_audit as evidence
from scripts.nhl_disagreement import MODELS
from scripts.nhl_forward_extension import FREEZE, KEYS, ORIGINAL, TEAMS, checked
from scripts.nhl_home_special_teams import sources
from scripts.nhl_ice_time import evaluate, summarize_predictions
from services.hockey_v4 import shot_quality

HAZARD = .04
PRECISION = 1/.4**2


class Change:
    """Posterior over run length after observing this team's earlier games."""

    def __init__(self):
        self.mass = np.ones(1)
        self.total = np.zeros(1)

    def summary(self):
        length = len(self.mass)-1
        if not length:
            return np.zeros(4)
        variance = 1/(PRECISION+np.arange(length+1))
        centers = self.total*variance
        mean = self.mass@centers
        spread = self.mass@(variance+centers**2)-mean**2
        return np.array([(1-HAZARD)*mean, self.mass[1:4].sum(), spread, centers[-1]])

    def update(self, value):
        if not np.isfinite(value):
            return
        variance = 1/(PRECISION+np.arange(len(self.mass)))
        prediction = variance*self.total
        prior = (1-HAZARD)*self.mass
        prior[0] += HAZARD
        density = np.exp(-.5*(value-prediction)**2/(1+variance))/np.sqrt(1+variance)
        posterior = density*prior
        self.mass = np.r_[0., posterior/posterior.sum()]
        self.total = np.r_[0., self.total+value]


def margins(root, frame):
    games = frame.reset_index().rename(columns={"home_score":"home_goal_count", "away_score":"away_goal_count"})
    original = games.game_date.le(str(FREEZE))
    history = {}
    for path, sha, group in [
        (root/"snapshots/2026-12-14/moneypuck.csv.gz", ORIGINAL, games[original]),
        (root/"research/extension-01/teams.csv.gz", TEAMS, games[~original])
    ]:
        history.update(shot_quality(checked(path, sha), group))
    xg = pd.DataFrame.from_dict(history, orient="index", columns=["all", "even"]).reindex(frame.index)
    xg["margin"] = (frame.home_score-frame.away_score).clip(-4, 4)
    return xg[["margin", "all", "even"]].to_numpy()


def surprises(frame, observations):
    base = frame.likelihood.to_numpy()
    if not ((base > 0) & (base < 1)).all() or not frame.home_win.isin([0, 1]).all():
        raise ValueError("Unverified references")
    x = np.column_stack([np.ones(len(base)), logit(base)])
    errors = np.full((len(base), 4), np.nan)
    errors[:, 0] = (frame.home_win.to_numpy()-base)/np.sqrt(base*(1-base))
    years = frame.year.to_numpy()
    for year in sorted(set(years)):
        for col, values in enumerate(observations.T):
            valid = np.isfinite(values)
            train, target = (years < year) & valid, (years == year) & valid
            if train.sum() < 500:
                continue
            beta = np.linalg.lstsq(x[train], values[train], rcond=None)[0]
            residuals = values-x@beta
            scale = residuals[train].std()
            if scale > 1e-8:
                errors[target, col+1] = residuals[target]/scale
    return errors.clip(-3, 3)


def design(frame, errors):
    if (frame.index.has_duplicates or not frame.game_date.is_monotonic_increasing
            or not frame.year.is_monotonic_increasing or errors.shape != (len(frame), 4)):
        raise ValueError("Unordered or unpaired data")
    teams = frame[["home_team_id", "away_team_id"]].to_numpy()
    ready = np.zeros(len(frame), bool)
    result = np.zeros((len(frame), 4, 4))
    season = None
    for ix in frame.groupby("game_date", sort=False).indices.values():
        year = frame.year.iloc[ix[0]]
        if year != season:
            states = defaultdict(lambda: [Change() for _ in range(4)])
            games = defaultdict(int)
            season = year
        if np.unique(teams[ix]).size != 2*len(ix):
            raise ValueError("Conflicting team date")
        for i in ix:
            h, a = teams[i]
            if min(games[h], games[a]) >= 5:
                ready[i] = True
                for j, (home, away) in enumerate(zip(states[h], states[a], strict=True)):
                    if len(home.mass) > 1 and len(away.mass) > 1:
                        result[i, j] = home.summary()-away.summary()
        for i in ix:
            for team, sign in zip(teams[i], (1, -1), strict=True):
                games[team] += 1
                for state, error in zip(states[team], errors[i], strict=True):
                    state.update(sign*error)
    m = result[:, :, 0]
    return dict(wins=m[:, :1], goals=m[:, 1:2], chances=m[:, 2:], joint=m,
                uncertainty=result[:, :, :3].reshape(len(frame), -1), fixed=result[:, :, 3]), ready


def run(root, dest):
    frame = sources(root)
    expanded = evidence.forecast(evidence.load(root))
    pd.testing.assert_frame_equal(frame[KEYS], expanded[KEYS], check_dtype=False, check_exact=False)
    values = margins(root, frame)
    votes = frame[MODELS].ge(.5).sum(axis=1)
    unanimous = frame.year.ge(2025) & votes.isin([0, len(MODELS)])
    for name, reference in [("live", frame.likelihood), ("expanded", expanded.half)]:
        current = frame.assign(likelihood=reference)
        inputs, ready = design(current, surprises(current, values))
        out = evaluate(current[KEYS].copy(), inputs, ready)
        before = reference.ge(.5).eq(frame.home_win)
        report = dict(reference=name, unanimous=int(unanimous.sum()), changes={})
        for method in inputs:
            after = out[method].ge(.5).eq(out.home_win)
            report["changes"][method] = dict(fixed=int((unanimous & after & ~before).sum()),
                                             lost=int((unanimous & before & ~after).sum()))
        summarize_predictions(out, list(inputs), ready, report, dest/name)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
