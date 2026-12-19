"""Estimate player finishing and prevention from past shots, before seeing lineups."""
import argparse
import os
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.nhl_ice_time import report
from scripts.nhl_regulation import load
from scripts.nhl_shot_context import FILES, boxes

PLAYERS = ("shooterPlayerId", "goalieIdForShot")


def contributions(x, value):
    variance = value * (1 - value)
    residual = x.goal - value
    sides = []
    for role, column in enumerate(PLAYERS):
        ids = pd.to_numeric(x[column], errors="coerce")
        ids = ids.where(ids.between(8000000, 8999999) & ids.mod(1).eq(0), 0).astype(int)
        data = pd.DataFrame(dict(game=x.game_id, home=(x.isHomeTeam == 1) ^ bool(role),
                                 role=role, player=ids, information=variance,
                                 score=(-1 if role else 1) * residual))
        # Preserve first occurrence to identify the first goalie facing a valid shot.
        sides.append(data.groupby(["game", "home", "role", "player"], sort=False).sum())
    return pd.concat(sides, verify_integrity=True)


def rotation(previous, date, effects):
    starters = [row[1][0][0] for row in previous[-10:]]
    consecutive = (date - previous[-1][2]).days == 1
    weights = [.25 if consecutive and player == starters[-1] else 1 for player in starters]
    return sum(w * effects[player] for w, player in zip(weights, starters, strict=True)) / sum(weights)


def projection(previous, date, effects):
    records = list(previous)
    features = []
    for role in (0, 1):
        for length in (5, 20):
            portion = records[-length:]
            features.append(sum(info * effects[role][player] for game in portion
                                for player, info, _ in game[role]) / len(portion))
    return np.array([*features, rotation(records, date, effects[1])])


def histories(games, players, observer=None):
    if (not games.game_date.is_monotonic_increasing or games.index.has_duplicates
            or not players.index.is_unique or not np.isfinite(players.values).all()):
        raise ValueError("Need unique games and finite player contributions")
    data = defaultdict(list)
    for (game, home, role, player), info, score in players.itertuples(name=None):
        data[game, home, role].append((player, info, score))
    team_history = defaultdict(lambda: deque(maxlen=20))
    total = [defaultdict(float), defaultdict(float)]
    information = [defaultdict(float), defaultdict(float)]
    effects = [defaultdict(float), defaultdict(float)]
    precision = [1/.25**2, 1/.10**2]
    estimates = np.zeros((len(games), 5))
    enough = np.zeros(len(games), dtype=bool)
    season = None
    teams = games[["home_team_id", "away_team_id"]].to_numpy()
    for date, ix in games.groupby("game_date", sort=False).indices.items():
        year = games.year.iloc[ix[0]]
        if len(np.unique(teams[ix])) != 2 * len(ix):
            raise ValueError("Repeated team on same date")
        if season is not None and year != season:
            for role in (0, 1):
                for player in total[role]:
                    total[role][player] *= .7
                    information[role][player] *= .7
                    effects[role][player] = total[role][player] / (precision[role] + information[role][player])
        season = year
        for i in ix:
            h, a = (team_history[t] for t in teams[i])
            if observer is not None:
                for side, previous in enumerate((h, a)):
                    if len(previous) >= 5:
                        observer(i, side, list(previous), date, effects[1])
            if min(len(h), len(a)) >= 5:
                enough[i] = True
                estimates[i] = projection(h, date, effects) - projection(a, date, effects)
        for i in ix:
            gid = games.index[i]
            if not all((gid, side, role) in data for side in (True, False) for role in (0, 1)):
                continue
            for side, team in zip((True, False), teams[i], strict=True):
                team_history[team].append((data[gid, side, 0], data[gid, side, 1], date))
                for role in (0, 1):
                    for player, info, score in data[gid, side, role]:
                        if player:
                            total[role][player] += score
                            information[role][player] += info
                            effects[role][player] = total[role][player] / (precision[role] + information[role][player])
    return dict(shooters=estimates[:, :2], goalies=estimates[:, 2:4], rotation=estimates[:, 4:],
                change=estimates[:, [0, 2]] - estimates[:, [1, 3]], joint=estimates), enough


def run(root, dest):
    games = load(root)
    players, audit = boxes(root, games, contributions, PLAYERS)
    features, enough = histories(games, players)
    report(games, features, enough, dict(files=FILES, audit=audit), dest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
