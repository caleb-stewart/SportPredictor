"""Estimate home-side calibration from strictly earlier NHL forecast errors."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.nhl_forward_extension import KEYS, checked, read
from scripts.nhl_home_special_teams import sources
from scripts.train_hockey_v4 import scores

ARCHIVE = "ccf45959d330772b16e698e060edeafc918c946003c195bb4ae01ed6cacc1e46"
SLATE = "b1bfc9b200ff0bcd264673e44385fb9efcc6629d8032264949bb66418d197f39"
BASES = ["likelihood", "twelve", "reference", "half"]
METHODS = ["league", "slope", "venue", "season", "close"]
TEAMS = ["home_team_id", "away_team_id"]


def load(root):
    folder = root/"research"
    data = pd.read_csv(checked(folder/"reduced-01/predictions.csv.gz", ARCHIVE), parse_dates=["game_date"],
                       index_col="game_id")
    rows = read(folder/"expanded/slates/2026-12-21.json", SLATE)
    new = pd.DataFrame([r for r in rows if "2026-12-19" <= r["game_date"] <= "2026-12-20"])
    if not (new.provider_final & ~new.provider_pending_final & new.verified_stats).all():
        raise ValueError("Unverified extension")
    new["home_win"] = (new.home_goal_count > new.away_goal_count).astype(int)
    new["game_date"] = pd.to_datetime(new.game_date)
    new["year"] = 2026
    fields = [*KEYS[:3], *TEAMS]
    games = pd.concat([sources(root)[fields], new.set_index("game_id")[fields]], verify_integrity=True)
    pd.testing.assert_frame_equal(data[KEYS[:3]], games[KEYS[:3]], check_dtype=False)
    return data.join(games[TEAMS], validate="one_to_one")


class Online:
    def __init__(self, scales):
        self.prior = np.diag(np.array(scales, float)**-2)
        self.information = np.zeros_like(self.prior)
        self.gradient = np.zeros(len(scales))
        self.seen = 0

    def before(self, x, retention):
        self.gradient *= retention
        self.information *= retention
        if self.seen < 100:
            return np.zeros(len(x))
        return x@np.linalg.solve(self.information+self.prior, self.gradient)

    def after(self, x, prob, y):
        self.gradient += x.T@(y-prob)
        self.information += x.T@((prob*(1-prob))[:, None]*x)
        self.seen += len(x)


def calibrate(frame, model):
    p = frame[model].to_numpy()
    if (frame.index.has_duplicates or not frame.game_date.is_monotonic_increasing
            or not frame.year.is_monotonic_increasing or frame[TEAMS].isna().any().any()
            or not ((p > 0) & (p < 1)).all() or not frame.home_win.isin([0, 1]).all()):
        raise ValueError("Expected chronological complete game pairs")
    teams = pd.Index(pd.unique(pd.concat([frame[k] for k in TEAMS])))
    ids = np.column_stack([teams.get_indexer(frame[k]) for k in TEAMS])
    one = np.ones((len(frame), 1))
    z, y = logit(p), frame.home_win.to_numpy()
    venue = np.eye(len(teams))[ids].mean(axis=1)
    inputs = dict(league=one, season=one, close=one,
                  slope=np.column_stack([one,z]), venue=np.column_stack([one,venue]))
    estimators = {k:Online([.08]) for k in ("league","season","close")}
    estimators.update(slope=Online([.08,.25]), venue=Online([.08]+[.10]*len(teams)))
    outputs = {k:p.copy() for k in METHODS}
    last = year = None
    for date, ix in frame.groupby("game_date", sort=False).indices.items():
        if np.unique(ids[ix]).size != len(ix)*2:
            raise ValueError("Repeated team date")
        season = frame.year.iloc[ix[0]]
        if season != year:
            estimators["season"] = Online([.08])
        retention = .5**((date-last).days/365) if last is not None else 1.
        for key, state in estimators.items():
            indices = ix[np.abs(p[ix]-.5) <= .05+1e-12] if key == "close" else ix
            x = inputs[key][indices]
            correction = state.before(x, 1. if key == "season" else retention)
            if len(indices):
                values = expit(z[indices]+correction)
                outputs[key][indices] = np.where(correction == 0, p[indices], values)
                state.after(x, p[indices], y[indices])
        year, last = season, date
    return pd.DataFrame(outputs, index=frame.index)


def audit(frame, bases, methods):
    results, choice = {}, {}
    for label, begin, end in [("screen",2018,2021), ("check",2022,2024), ("recent",2025,2026),
                              ("2025",2025,2025), ("2026",2026,2026)]:
        rows = frame[frame.year.between(begin, end)]
        delta = {}
        group = {}
        for k in bases:
            names = methods[k] if isinstance(methods, dict) else methods
            options = [k+"_"+m for m in names]
            stats = scores(rows, [k, *options])
            hit = rows[k].ge(.5).eq(rows.home_win)
            if label == "screen":
                valid = [m for m in options if stats[m]["correct"] >= stats[k]["correct"] and
                         all(stats[m][term] < stats[k][term] for term in ("log_loss","brier"))]
                choice[k] = min(valid, key=lambda m:(-stats[m]["correct"],stats[m]["log_loss"],m), default=k)
            close = (rows[k]-.5).abs().le(.05+1e-12)
            for m in options:
                other = rows[m].ge(.5).eq(rows.home_win)
                delta[m] = other.astype(int)-hit.astype(int)
                stats[m].update(close_gain=int((close & ~hit & other).sum()), close_loss=int((close & hit & ~other).sum()))
            group[k] = stats
        d = pd.DataFrame(delta)
        d["games"] = 1
        weeks = d.groupby(rows.game_date.dt.to_period("W")).sum().to_numpy()
        if len(weeks) < 8:
            raise ValueError("Insufficient weeks")
        draws = np.random.default_rng(42).multinomial(len(weeks), np.full(len(weeks), 1/len(weeks)), size=5000)@weeks
        change = d.iloc[:, :-1].mean()
        radius = float(np.quantile(np.abs(draws[:, :-1]/draws[:, [-1]]-change.to_numpy()).max(axis=1), .95))
        results[label] = dict(scores=group, intervals={m:[v-radius,v+radius] for m,v in change.items()})
        print(label, {k:[s["correct"] for s in v.values()] for k,v in group.items()}, flush=True)
    results["choice"] = choice
    print(choice)
    return results


def run(root, dest):
    frame = load(root)
    for key in BASES:
        frame = frame.join(calibrate(frame,key).add_prefix(key+"_"), validate="one_to_one")
    report = audit(frame, BASES, METHODS)
    dest.mkdir(exist_ok=False)
    frame.to_csv(dest/"predictions.csv.gz", compression={"method":"gzip", "mtime":0})
    (dest/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
