"""Replay and freeze discipline forecasts from historical penalty logs."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from scripts.nhl_consensus_replay import checked
from scripts.nhl_ice_time import correction, evaluate, summarize_predictions
from scripts.nhl_possession import boxes
from scripts.nhl_regulation import load
from scripts.nhl_shot_context import histories
from services.nhl_discipline import features, new, offseason, summarize, update

SCHEDULE = "3353b637227b3b8202832a2536ff95d6ca1172f939c4e7f762389f0ccd789cf0"
KEYS = ["discipline_minor", "discipline_obstruction", "discipline_drawnAgainst"]


def build(games, data):
    states, values, enough = {}, [], []
    year = None
    counts = {}
    for side in (1, 0):
        for gid, row in data.xs(side, level=1, axis=1)[KEYS].iterrows():
            counts.setdefault(gid, []).append(row.tolist())
    for row in games.itertuples():
        if year != row.year:
            for state in states.values():
                offseason(state)
            year = row.year
        h, a = [states.setdefault(str(k), new()) for k in (row.home_team_id, row.away_team_id)]
        values.append(features(h, a))
        enough.append(min(h["games"], a["games"]) >= 5)
        if row.Index in counts:
            own, other = counts[row.Index]
            update(h, own, other)
            update(a, other, own)
    reference, ready = histories(games, data.loc[:, KEYS], ("discipline",))
    np.testing.assert_array_equal(ready, enough)
    np.testing.assert_allclose(reference["discipline"], values, rtol=0, atol=1e-10)
    return np.asarray(values), ready, states, counts


def audit(rows, games, counts):
    seen, mismatches = set(), []
    for row in rows:
        gid = row["game_id"]
        if gid not in games.index:
            continue
        g = games.loc[gid]
        if (gid in seen or row["game_date"] != str(g.game_date.date())
                or (row["home_team_id"], row["away_team_id"]) != (g.home_team_id, g.away_team_id)
                or (row["home_goal_count"], row["away_goal_count"]) != (g.home_score, g.away_score)):
            raise ValueError("Ambiguous schedule or result")
        seen.add(gid)
        if summarize(row) != counts[gid]:
            mismatches.append(gid)
    if seen != set(games.index):
        raise ValueError("Incomplete Home Lab comparison")
    return dict(compared=len(seen), mismatches=mismatches)


def run(root, dest):
    games = load(root)
    data, result = boxes(root, games)
    x, enough, states, counts = build(games, data)
    rows = json.loads(checked(root/"research/units/schedule.json", SCHEDULE).read_bytes())
    result["official"] = audit(rows, games[games.year == 2026], counts)
    print("Official check", result["official"], flush=True)
    totals = x[:, ::3]
    inputs = dict(total=totals, net=totals[:, ::2]-totals[:, 1::2], breakdown=x)
    frame = evaluate(games.copy(), inputs, enough)
    frame["half"] = expit(.5*(logit(frame.likelihood) + logit(frame.breakdown)))
    summarize_predictions(frame, [*inputs, "half"], enough, result, dest)
    choice = result["choice"]
    if choice == "likelihood":
        return
    train = (games.year < 2026).to_numpy() & enough
    matrix = inputs["breakdown" if choice == "half" else choice]
    beta = correction(matrix[train], np.eye(matrix.shape[1]), games.likelihood.to_numpy()[train],
                      games.home_win.to_numpy()[train])
    weights = np.zeros(12)
    if choice == "total":
        weights[::3] = beta
    elif choice == "net":
        weights[::6] = beta
        weights[3::6] = -beta
    else:
        weights = beta * (.5 if choice == "half" else 1)
    test = (games.year == 2026).to_numpy() & enough
    np.testing.assert_allclose(expit(logit(games.likelihood.to_numpy()[test]) + x[test] @ weights),
                               frame[choice].to_numpy()[test], atol=1e-12, rtol=0)
    spec = dict(teams=states, weights=weights.tolist(), through=str(games.game_date.max().date()), choice=choice)
    (dest/"spec.json").write_text(json.dumps(spec, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
