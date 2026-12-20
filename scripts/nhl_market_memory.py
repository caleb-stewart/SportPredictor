"""Replay NHL winners using team strengths inferred only from earlier quotes."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.forecast_audit import simultaneous
from scripts.nhl_consensus_replay import accepted, HASHES, checked
from scripts.nhl_disagreement import MODELS
from scripts.nhl_evidence_audit import forecast, load
from scripts.nhl_home_special_teams import sources
from scripts.train_hockey_v4 import scores

FILTERS = {"strength": (.30, 120.), "residual": (.16, 30.)}
METHODS = [f"{model}_{weight}" for model in FILTERS for weight in ("half", "full", "precision")]


class Rating:
    def __init__(self, n, sd, life):
        self.center = np.zeros(n)
        self.prior = np.eye(n)*sd**2
        self.cov = self.prior.copy()
        self.life = life

    def drift(self, days, reset):
        keep = .5 if reset else .5**(days/self.life)
        self.center *= keep
        self.cov = self.cov*(keep**2)+self.prior*(1-keep**2)

    def contrast(self, z):
        v = ((z@self.cov)*z).sum(axis=1)
        v0 = ((z@self.prior)*z).sum(axis=1)
        return z@self.center, np.clip(1-v/v0, 0, 1)

    def record(self, z, observed):
        cross = z@self.cov
        gain = np.linalg.solve(cross@z.T+np.eye(len(z))*.18**2, cross).T
        self.center += gain@(observed-z@self.center)
        self.cov -= gain@cross
        self.cov = (self.cov+self.cov.T)*.5


def path(frame):
    if (frame.index.has_duplicates or not frame.game_date.is_monotonic_increasing
            or not frame.year.is_monotonic_increasing or frame.game_date.isna().any()
            or frame[["home_team_id","away_team_id"]].isna().any().any()
            or not frame.base.between(0, 1, inclusive="neither").all()
            or not frame.quote.dropna().between(0, 1, inclusive="neither").all()):
        raise ValueError("Need complete ordered games and valid prices")
    teams = pd.Index(pd.unique(pd.concat([frame.home_team_id, frame.away_team_id])))
    n = len(teams)
    ids = np.column_stack([teams.get_indexer(frame[s+"_team_id"]) for s in ("home","away")])
    states = {k:Rating(n, *opts) for k,opts in FILTERS.items()}
    count, last = np.zeros(n), np.zeros(n)
    ready = np.zeros(len(frame), dtype=bool)
    delta = {key:np.zeros(len(frame)) for key in METHODS}
    base = logit(frame.base.to_numpy())
    prices = logit(frame.quote.to_numpy())
    prev, season = None, None
    for date, ix in frame.groupby("game_date", sort=False).indices.items():
        yr = frame.year.iloc[ix[0]]
        if len(np.unique(ids[ix])) != 2*len(ix) or not frame.year.iloc[ix].eq(yr).all():
            raise ValueError("Ambiguous calendar date")
        if prev is not None:
            for state in states.values():
                state.drift((date-prev).days, yr != season)
        if yr != season:
            count.fill(0)
            last.fill(0)
        prev, season = date, yr
        h, a = ids[ix].T
        z = np.eye(n)[h]-np.eye(n)[a]
        yesterday = date.toordinal()-1
        home = .16+.14*((last[a]==yesterday).astype(float)-(last[h]==yesterday))
        ready[ix] = np.all(count[ids[ix]] >= 3, axis=1)
        offsets = {"strength":home, "residual":base[ix]}
        for name, state in states.items():
            mean, confidence = state.contrast(z)
            error = mean+offsets[name]-base[ix]
            delta[name+"_full"][ix] = error
            delta[name+"_half"][ix] = .5*error
            delta[name+"_precision"][ix] = .5*confidence*error
        valid = np.isfinite(prices[ix])
        if valid.any():
            for name, state in states.items():
                state.record(z[valid], (prices[ix]-offsets[name])[valid])
            count[ids[ix[valid]]] += 1
        last[ids[ix]] = date.toordinal()
    out = frame.copy()
    out["ready"] = ready
    for key in METHODS:
        out[key] = np.where(ready, expit(base+delta[key]), out.base)
    return out


def report(frame):
    data = {}
    for key, begin, end in [("screen", 2024, 2024), ("2025", 2025, 2025), ("2026", 2026, 2026),
                            ("recent", 2025, 2026)]:
        group = frame[frame.year.between(begin, end)]
        stats = scores(group, ["base", *METHODS])
        if key == "screen":
            winners = [k for k in METHODS if stats[k]["correct"] >= stats["base"]["correct"]
                       and all(stats[k][m] < stats["base"][m] for m in ("log_loss", "brier"))]
            data["choice"] = min(winners, key=lambda k:(-stats[k]["correct"], stats[k]["log_loss"], k),
                                 default="base")
        before = group.base.ge(.5).eq(group.home_win)
        for name in METHODS:
            after = group[name].ge(.5).eq(group.home_win)
            stats[name]["fixed"] = int((group.same & after & ~before).sum())
            stats[name]["lost"] = int((group.same & before & ~after).sum())
            stats[name]["missing_quote_net"] = int((after.astype(int)-before)[group.quote.isna()].sum())
        data[key] = dict(scores=stats, intervals=simultaneous(group, "base", METHODS),
                         games=len(group), eligible=int(group.ready.sum()), accepted=int(group.quote.count()),
                         recovered=int((group.ready & group.quote.isna()).sum()))
        print(key, data["choice"], int(group.ready.sum()), {k:v["correct"] for k,v in stats.items()})
    return data


def run(root, dest):
    folder = root/"research/pregame-prices"
    archive, odds = [pd.read_parquet(checked(folder/(k+".parquet"), HASHES[k])) for k in ("games","odds")]
    data = sources(root)
    data = data[data.year.ge(2024)].copy()
    prices = accepted(data, archive, odds)
    votes = data[MODELS].ge(.5).sum(axis=1)
    games = data[["year", "game_date", "home_team_id", "away_team_id", "home_win"]].copy()
    games["same"] = votes.isin([0, len(MODELS)])
    games["quote"] = [np.mean(list(prices[i].values())) if i in prices else np.nan for i in games.index]
    expanded = forecast(load(root)).loc[games.index]
    pd.testing.assert_frame_equal(expanded[["game_date", "home_win"]], games[["game_date", "home_win"]],
                                  check_dtype=False)
    dest.mkdir(exist_ok=False)
    result = {"inputs":HASHES}
    for label, baseline in [("live",data.likelihood), ("expanded",expanded.half)]:
        out = path(games.assign(base=baseline))
        result[label] = report(out)
        out.to_csv(dest/(label+".csv.gz"), compression={"method":"gzip","mtime":0})
    (dest/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
