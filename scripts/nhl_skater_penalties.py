"""Project future NHL minors using earlier player deployment and penalty credits."""
import argparse
from collections import defaultdict, deque
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import nhl_home_opportunities as pp, nhl_possession
from scripts.nhl_forward_extension import KEYS, checked
from scripts.nhl_home_calibration import TEAMS, audit
from scripts.nhl_ice_time import evaluate
from scripts.nhl_scoring_process import LITE
from scripts.nhl_team_depth import skaters
from scripts.nhl_travel_distance import BASES
from services import nhl_penalty_ratings as penalty

CREDITS = ["committed_by_player_id", "drawn_by_player_id"]


def minors(root, games, calls):
    folder = root/"research"
    old = pd.read_parquet(checked(folder/"pregame-prices/playbyplay.parquet", nhl_possession.DIGEST),
                          columns=["game_id", "game_date", "event_id", "period", "time_in_period",
                                   "owner_team", *CREDITS],
                          filters=[("event_type", "=", "penalty"), ("duration", "=", 2), ("period", "<=", 3)])
    new = pd.read_parquet(checked(folder/"expanded/sportsdataverse/play_by_play_lite_2027.parquet", LITE),
                          columns=["game_id", "game_date", "event_id", "period", "period_time",
                                   "event_team_abbr", "event_player_1_id", "event_player_2_id",
                                   "event_player_1_type", "event_player_2_type"],
                          filters=[("event_type", "=", "PENALTY"), ("penalty_minutes", "=", 2),
                                   ("period", "<=", 3)])
    if not (new.event_player_1_type.eq("PenaltyOn") & new.event_player_2_type.eq("DrewBy")).all():
        raise ValueError("Unexpected player roles")
    new = new.rename(columns=dict(period_time="time_in_period", event_team_abbr="owner_team",
                                  event_player_1_id=CREDITS[0], event_player_2_id=CREDITS[1]))
    new["time_in_period"] += ":00"
    x = pd.concat([old, new[new.game_date > "2026-12-18"]], ignore_index=True)
    x = x[x.game_id.isin(calls)].copy()
    gid = x.game_id
    x["home"] = x.owner_team.eq(gid.map(games.home_team))
    if (x.duplicated(["game_id", "event_id"]).any()
            or x.game_date.ne(gid.map(games.game_date.dt.strftime("%Y-%m-%d"))).any()
            or (~x.home & x.owner_team.ne(gid.map(games.away_team))).any()):
        raise ValueError("Inconsistent penalty data")
    sides = x.groupby(["game_id", "period", "time_in_period"]).home.transform("nunique")
    minor = x[sides.eq(1)]
    rejected = set()
    for side in (0, 1):
        n = minor.loc[minor.home.eq(side == 0), "game_id"].value_counts()
        rejected.update(g for g, v in calls.items() if n.get(g, 0) != v[side][0])
    if rejected != {2026020577}:
        raise ValueError("Changed penalty reconciliation")
    return minor[~minor.game_id.isin(rejected)], rejected


def load(root):
    frame, games, sides = skaters(root)
    prior, boxes, calls = pp.load(root)
    pd.testing.assert_frame_equal(frame[KEYS+TEAMS], prior[KEYS+TEAMS])
    events, rejected = minors(root, games, calls)
    rosters = pd.concat(sides, ignore_index=True)
    rosters = rosters[rosters.game_id.isin(set(calls)-rejected)].copy()
    for side, name in enumerate(CREDITS):
        ids = events.dropna(subset=[name]).copy()
        ids["home_away"] = np.where(ids.home.eq(side == 0), "home", "away")
        ids["player_id"] = ids[name].astype(int)
        key = ["game_id", "home_away", "player_id"]
        counts = ids.groupby(key).size().rename(name)
        rosters = rosters.join(counts, on=key, validate="one_to_one")
        rosters[name] = rosters[name].fillna(0)
        print(name, int(rosters[name].sum()), "credited of", len(events), flush=True)
    return frame, rosters, calls, boxes


def project(frame, records, calls):
    if frame.index.has_duplicates or not frame.game_date.is_monotonic_increasing:
        raise ValueError("Invalid game order")
    player, n = pd.factorize(records.player_id)
    team_rows = records.groupby(["game_id", "home_away"]).indices
    obs = records[["seconds", *CREDITS]].to_numpy(float)
    obs[:, 0] /= 1000
    history = np.zeros((len(n), 3))
    usage = defaultdict(lambda:deque(maxlen=12))
    state = penalty.initial()
    clubs = frame[TEAMS].to_numpy()
    prediction = np.zeros((len(frame), 2))
    actual = np.full_like(prediction, np.nan)
    ready = np.zeros(len(frame), bool)
    projection = np.zeros((len(frame), 2, 2, 2))
    last = None
    for day, ix in frame.groupby("game_date", sort=False).indices.items():
        if np.unique(clubs[ix]).size != 2*len(ix):
            raise ValueError("Repeated club")
        if last is not None:
            history *= .5**((day-last).days/365)
        last = day
        year = frame.year.iloc[ix[0]]
        if year != state["year"]:
            usage.clear()
            penalty.season(state, int(year))
        rates = (history[:, 1:]+30*np.array([.13, .11]))/(history[:, :1]+30)
        for i in ix:
            ready[i] = all(len(usage[t]) >= 3 for t in clubs[i])
            for side, club in enumerate(clubs[i]):
                opponent = clubs[i, 1-side]
                prediction[i, side] = penalty.expected(state["league"][side], penalty.team(state, club),
                                                      penalty.team(state, opponent))[0]
                if ready[i]:
                    for j, length in enumerate((3, 12)):
                        rows = np.concatenate(list(usage[club])[-length:])
                        minutes = obs[rows, 0]
                        projection[i, side, j] = (18/minutes.sum())*(minutes@rates[player[rows]])
        for i in ix:
            gid = frame.index[i]
            if gid not in calls:
                continue
            actual[i] = [k[0] for k in calls[gid]]
            penalty.advance(state, *clubs[i], calls[gid])
            for j, side in enumerate(("home", "away")):
                rows = team_rows.get((gid, side))
                if rows is not None:
                    usage[clubs[i, j]].append(rows)
                    history[player[rows]] += obs[rows]
    return prediction, actual, projection, ready


def changes(years, prediction, actual, x, ready):
    delta = np.zeros_like(prediction)
    for year in np.unique(years):
        train = (years < year) & ready & np.isfinite(actual).all(axis=1)
        test = (years == year) & ready
        if train.sum() < 500 or not test.any():
            continue
        a = x[train].reshape(-1, 2)
        y = (actual[train]-prediction[train]).ravel()
        mean, scale = a.mean(axis=0), np.maximum(a.std(axis=0), 1e-6)
        z = (a-mean)/scale
        coef = np.linalg.solve(z.T@z+200*np.eye(2), z.T@y)
        delta[test] = ((x[test]-mean)/scale)@coef
    return np.maximum(delta, -prediction)


def run(root, dest):
    frame, rosters, calls, _ = load(root)
    prediction, actual, projection, ready = project(frame, rosters, calls)
    short, long = projection.transpose(2, 0, 1, 3)
    inputs = {}
    errors = {"original":((actual-prediction)**2).mean(axis=1)}
    for name, values in [("short", short), ("long", long), ("difference", short-long)]:
        # Team charges depend on its skaters and opponents drawing penalties.
        x = np.stack([values[:, :, 0], values[:, ::-1, 1]], axis=2)
        d = changes(frame.year.to_numpy(), prediction, actual, x, ready)
        inputs[name] = np.column_stack([d[:, 0]-d[:, 1], d.sum(axis=1)])
        errors[name] = ((actual-prediction-d)**2).mean(axis=1)
    inputs["joint"] = np.column_stack(list(inputs.values()))
    inputs["rates"] = (projection[:, 0]-projection[:, 1]).reshape(len(frame), -1)
    for key in BASES:
        fitted = evaluate(frame[KEYS].assign(likelihood=frame[key]), inputs, ready)
        frame = frame.join(fitted[list(inputs)].add_prefix(key+"_"), validate="one_to_one")
    report = audit(frame, BASES, list(inputs))
    losses = pd.DataFrame(errors, index=frame.index)
    for label, lo, hi in [("screen", 2018, 2021), ("check", 2022, 2024), ("recent", 2025, 2026),
                          ("2025", 2025, 2025), ("2026", 2026, 2026)]:
        mask = frame.year.between(lo, hi)
        report[label]["mse"] = losses[mask].mean().to_dict()
        report[label]["ready"] = int(ready[mask].sum())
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
