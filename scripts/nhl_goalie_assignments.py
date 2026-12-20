"""Pregame NHL goalie assignments using preceding relief appearances and team context."""
import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.nhl_forward_extension import KEYS, checked
from scripts.nhl_home_special_teams import sources
from scripts.nhl_ice_time import evaluate, summarize_predictions
from scripts.nhl_shot_context import boxes
from scripts.nhl_shot_talent import PLAYERS, contributions, histories
from scripts.nhl_starter_audit import OFFICIAL
from scripts.nhl_starter_projection import Choices, goalie_forecasts, project

RECEIPTS = "56c4799c7caa6e9ce8d7dd1bc771f2bad635ac6f5556381ac180f2bd1689dd46"


def with_counts(x, value):
    frame = contributions(x, value)
    attempts = x.groupby([x.game_id, x.isHomeTeam.eq(0), x.goalieIdForShot]).size()
    attempts.index.names = ["game", "home", "player"]
    frame["attempts"] = attempts.reindex(frame.index.droplevel("role"), fill_value=0).to_numpy()
    return frame


def context(previous, pid, day, team, attempts, probability, share, ability):
    trouble = .5-probability
    appearances = []
    for _, goalies, date in reversed(previous):
        for pos, (person, _, saved) in enumerate(goalies):
            if person == pid and pid:
                appearances.append(((day-date).days, pos, len(goalies), saved, attempts.get((team, date, pid), 0)))
    last = appearances[0] if appearances else (30, 0, 1, 0., 0)
    starts = [row for row in appearances if row[1] == 0]
    span = starts[0][0] if starts else 30
    load = sum(r[4] for r in appearances if r[0] <= 7)
    return [trouble*share, trouble*ability*10, trouble*(pid == 0),
            last[1] > 0, last[1] == 0 and last[2] > 1, last[0] == 1,
            last[3]/3, last[4]/40, load/120, sum(r[3] for r in appearances[:4])/5,
            sum(r[4] for r in appearances if r[0] < span)/40,
            (last[0] == 1)*last[4]/40, (span == 2)*share]


def extended(games, players, attempts, original, observed):
    choices = Choices(len(games))
    extra = np.zeros((*choices.ids.shape, 13))
    teams = games[["home_team_id", "away_team_id"]].to_numpy()
    odds = games.likelihood.to_numpy()

    def remember(i, side, previous, date, effects):
        pos = 2*i+side
        choices.record(i, side, previous, date, effects)
        for j, pid in enumerate(choices.ids[pos]):
            if pid < 0:
                break
            extra[pos, j] = context(previous, pid, date, teams[i, side], attempts,
                                    odds[i] if not side else 1-odds[i],
                                    choices.x[pos, j, 2], choices.skill[pos, j])

    _, enough = histories(games, players, remember)
    np.testing.assert_array_equal(original.ids, choices.ids)
    choices.x = np.concatenate([choices.x, extra], axis=2)
    values, eligible, _ = project(choices, np.repeat(games.year.to_numpy(), 2), observed)
    return choices, values, eligible & enough


def first_reports(games, records):
    selected = {}
    for record in records:
        gid = record["game_id"]
        if gid not in games.index or record["league"] != "nhl":
            continue
        g = games.loc[gid]
        when, start = [pd.Timestamp(record[k]) for k in ("observed", "scheduled")]
        if (start != pd.Timestamp(g.time_start) or not 600 <= (start-when).total_seconds() <= 36*3600
                or any(record[s+"_team_id"] != g[s+"_team_id"] for s in ("home", "away"))):
            continue
        starters = [[p["player"] for p in record["roster"][s]
                     if p["position"] == "G" and p["starter"] and not p["scratch"]] for s in ("home", "away")]
        if any(len(ids) != 1 or not ids[0] for ids in starters) or starters[0] == starters[1]:
            continue
        if gid not in selected or when < selected[gid][0]:
            selected[gid] = (when, starters[0][0], starters[1][0])
    return selected


def identity(root, games, old, new, observed, selected):
    bundle = joblib.load(checked(root/"models/20261214/nhl/private.joblib", OFFICIAL))
    official = np.zeros_like(observed)
    reports = np.zeros_like(observed)
    for i, gid in enumerate(games.index):
        for side, loc in enumerate(("H", "R")):
            ids = [v["playerId"] for v in bundle["goalies"].get(gid, [])
                   if v["gameId"] == gid and v["homeRoad"] == loc and v["gamesStarted"] == 1]
            if len(ids) == 1:
                official[2*i+side] = ids[0]
        if gid in selected:
            reports[2*i:2*i+2] = selected[gid][1:]
    result = {}
    years = np.repeat(games.year.to_numpy(), 2)
    for label, lower, upper in [("screen", 2018, 2021), ("check", 2022, 2024), ("recent", 2025, 2026)]:
        mask = (years >= lower) & (years <= upper) & (old >= 0) & (new >= 0)
        result[label] = {}
        for name, y in (("official", official), ("proxy", observed)):
            paired = mask & (y > 0)
            result[label][name] = dict(total=int(paired.sum()), original=int((paired & (old == y)).sum()),
                                       revised=int((paired & (new == y)).sum()))
    common = (reports > 0) & (observed > 0)
    result["confirmed"] = dict(games=len(selected), paired=int(common.sum()),
                               reports=int((common & (reports == observed)).sum()),
                               original=int((common & (old == observed)).sum()),
                               revised=int((common & (new == observed)).sum()))
    return result


def run(root, dest):
    games = sources(root)
    manifest = json.loads(checked(root/"research/availability/goalie-receipts.json", RECEIPTS).read_bytes())
    records = [json.loads(checked(root/"daily/20261214"/name, digest).read_bytes())
               for name, digest in manifest.items()]
    selected = first_reports(games, records)
    data, _ = boxes(root, games, with_counts, PLAYERS)
    attempts = {}
    rows = data.pop("attempts").xs(1, level="role")
    for (gid, home, player), count in rows.items():
        team = games.at[gid, "home_team_id" if home else "away_team_id"]
        attempts[team, games.at[gid, "game_date"], player] = count
    old, prior, ready, _, _, observed = goalie_forecasts(games, data)
    new, values, eligible = extended(games, data, attempts, old, observed)
    np.testing.assert_array_equal(eligible, ready)
    report = dict(identity=identity(root, games, old.picks, new.picks, observed, selected))
    print(report, flush=True)
    inputs = dict(original=prior[:, :1], expected=values[:, :1], best=values[:, 1:],
                  change=values[:, :1]-prior[:, :1], joint=values)
    out = evaluate(games[KEYS].copy(), inputs, ready)
    np.testing.assert_allclose(out.original, games.weighted, atol=1e-10, rtol=0)
    summarize_predictions(out, list(inputs), ready, report, dest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
