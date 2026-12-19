"""Evaluate penalty risk adjusted for the opponent's earlier games."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.nhl_consensus_replay import checked
from scripts.nhl_discipline import SCHEDULE
from scripts.nhl_ice_time import correction, evaluate, summarize_predictions
from scripts.nhl_possession import DIGEST, FIELDS, audit
from scripts.nhl_regulation import load
from services.nhl_discipline import CONTACT, OBSTRUCTION, summarize
from services.nhl_penalty_ratings import advance, features, initial, season

INPUTS = {"opportunity": [0], "ratings": [4, 5], "types": [1, 2, 3], "joint": list(range(6))}


def penalties(root, games):
    path = checked(root/"research/pregame-prices/playbyplay.parquet", DIGEST)
    data = {}
    for year, group in games.groupby("year"):
        raw = pd.read_parquet(path, columns=FIELDS, filters=[("season", "=", int(year*10000 + year+1))])
        events, skipped = audit(raw, group)
        minor = events[events.event_type.eq("penalty") & events.duration.eq(2)]
        calls = minor.groupby(["game_id", "period", "seconds"]).home.transform("nunique")
        minor = minor[calls.eq(1)]
        for gid in group.index.difference(skipped):
            data[gid] = [[0]*3, [0]*3]
        for row in minor.itertuples():
            v = data[row.game_id][int(not row.home)]
            v[0] += 1
            v[1] += row.desc_key in OBSTRUCTION
            v[2] += row.desc_key in CONTACT
    return data


def replay(games, data):
    if games.index.has_duplicates or not games.game_date.is_monotonic_increasing:
        raise ValueError("Invalid game order")
    state = initial()
    design = np.zeros((len(games), 6))
    ready = np.zeros(len(games), bool)
    teams = games[["home_team_id", "away_team_id"]].to_numpy()
    years = games.year.to_numpy()
    for ix in games.groupby("game_date", sort=False).indices.values():
        if len(np.unique(teams[ix])) != len(ix)*2:
            raise ValueError("Team scheduled twice")
        season(state, int(years[ix[0]]))
        for i in ix:
            design[i], ready[i] = features(state, *teams[i])
        for i in ix:
            if games.index[i] in data:
                advance(state, *teams[i], data[games.index[i]])
    return state, design, ready


def run(root, dest):
    games = load(root)
    data = penalties(root, games)
    rows = json.loads(checked(root/"research/units/schedule.json", SCHEDULE).read_bytes())
    recent = set(games.index[games.year == 2026])
    official = {g["game_id"]: summarize(g, by_type=True) for g in rows if g["game_id"] in recent}
    if set(official) != recent or any(data[k] != v for k, v in official.items()):
        raise ValueError("Different penalty classifications")
    state, x, ready = replay(games, data)
    frame = evaluate(games.copy(), {k: x[:, ix] for k, ix in INPUTS.items()}, ready)
    frame["fixed"] = np.where(ready, expit(logit(games.likelihood) + .09*x[:, 0]), games.likelihood)
    metrics = dict(compared=len(official), skipped=games.index.difference(data).tolist())
    summarize_predictions(frame, [*INPUTS, "fixed"], ready, metrics, dest)
    name = metrics["choice"]
    if name == "likelihood":
        return
    weights = np.zeros(x.shape[1])
    if name == "fixed":
        weights[0] = .09
    else:
        train = (games.year < 2026).to_numpy() & ready
        cols = INPUTS[name]
        weights[cols] = correction(x[train][:, cols], np.eye(len(cols)), games.likelihood.to_numpy()[train],
                                   games.home_win.to_numpy()[train])
    test = (games.year == 2026).to_numpy() & ready
    np.testing.assert_allclose(expit(logit(games.likelihood.to_numpy()[test]) + x[test] @ weights),
                               frame[name].to_numpy()[test], atol=1e-12, rtol=0)
    spec = dict(state=state, weights=weights.tolist(), through=str(games.game_date.max().date()), choice=name)
    (dest/"spec.json").write_text(json.dumps(spec, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
