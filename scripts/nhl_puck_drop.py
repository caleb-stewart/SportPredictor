"""Measure schedule density, turnaround time and local-clock corrections to V4.1."""
import argparse
import os
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.nhl_consensus_replay import checked
from scripts.nhl_ice_time import evaluate, summarize_predictions
from scripts.nhl_regulation import load
from services.nhl_turnaround import effects

DIGEST = "ca09232984a5655393da4d26f26960c919a29211e1a01849481f555a009aafa1"


def design(games):
    if games.index.has_duplicates or not games.game_date.is_monotonic_increasing:
        raise ValueError("Expected unique chronological schedule")
    times = pd.to_datetime(games.time_start, utc=True, errors="raise")
    if times.isna().any() or not ((times.dt.tz_localize(None)-games.game_date).dt.days.isin([0, 1])).all():
        raise ValueError("Schedule date mismatch")
    groups = {name: np.zeros((len(games), width)) for name, width in
              (("gap", 6), ("density", 6), ("clock", 3), ("adjusted", 5))}
    ready = np.zeros(len(games), bool)
    history = defaultdict(lambda: deque(maxlen=9))
    for ix in games.groupby("game_date", sort=False).indices.values():
        seen, updates = set(), []
        for i in ix:
            row = games.iloc[i]
            h, a = row.home_team_id, row.away_team_id
            if h == a or seen.intersection((h, a)):
                raise ValueError("Duplicate team on date")
            seen.update((h, a))
            prior = [history[row.year, team] for team in (h, a)]
            now = times.iloc[i].to_pydatetime()
            if all(prior):
                ready[i] = True
                for matrix, home, away in zip(groups.values(), effects(h, h, now, prior[0]),
                                               effects(a, h, now, prior[1]), strict=True):
                    matrix[i] = np.subtract(home, away, dtype=float)
            updates.extend((past, (now, h, row.period_ending != "REG")) for past in prior)
        for past, item in updates:
            past.append(item)
    groups["joint"] = np.hstack(list(groups.values()))
    return groups, ready


def run(root, dest):
    games = load(root)
    x, ready = design(games)
    frame = evaluate(games, x, ready)
    path = checked(root/"research/disagreement-01/predictions.csv.gz", DIGEST)
    previous = pd.read_csv(path, index_col="game_id", parse_dates=["game_date"])
    cols = ["game_date", "year", "home_win", "likelihood"]
    pd.testing.assert_frame_equal(previous[cols], frame[cols])
    mask = frame.year.ge(2025) & ~previous.split
    correct = frame.likelihood.ge(.5).eq(frame.home_win)
    changes = {}
    for key in x:
        win = frame[key].ge(.5).eq(frame.home_win)
        changes[key] = {"corrected": int((mask & ~correct & win).sum()),
                        "introduced": int((mask & correct & ~win).sum())}
    print("Changes on previously unanimous calls", changes)
    summarize_predictions(frame, list(x), ready, dict(unanimous=changes), dest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
