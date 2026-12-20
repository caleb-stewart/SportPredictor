"""Measure schedule density, turnaround time and local-clock corrections to V4.1."""
import argparse
import math
import os
from collections import defaultdict, deque
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from scripts.nhl_consensus_replay import checked
from scripts.nhl_ice_time import evaluate, summarize_predictions
from scripts.nhl_regulation import load
from services.nhl_situations import CLUB

DIGEST = "ca09232984a5655393da4d26f26960c919a29211e1a01849481f555a009aafa1"
ZONES = {k: ZoneInfo("America/" + name) for k, name in CLUB.items()}


def offset(team, now):
    return now.astimezone(ZONES[team]).utcoffset().total_seconds() / 3600


def clock(utc_hour, shift):
    # Hours after local midnight up to 04:00 count as late evening.
    hour = (utc_hour + shift - 4) % 24 + 4
    return np.array([max(0, 17-hour), max(0, hour-20), hour-19])


def effects(team, rink, now, previous):
    last, site, _ = previous[-1]
    gaps = [(now-date).total_seconds()/3600 for date, _, _ in previous]
    gap = gaps[-1]
    if min(gaps) <= 0:
        raise ValueError("Nonpositive time gap")
    recovery = np.array([max(0, h-gap) for h in (24, 36, 54, 84)] + [gap < 26, gap > 120], dtype=float)
    workload = np.array([sum(d <= h for d in gaps) for h in (72, 120, 168)] + [
        sum(math.exp(-d/48) for d in gaps),
        sum(math.exp(-d/48)*extra for d, (_, _, extra) in zip(gaps, previous, strict=True)),
        int(gap < 36 and previous[-1][2])])
    origin = offset(team, now)
    destination = offset(rink, now)
    hours = now.hour + now.minute/60
    old = offset(site, last) if gap <= 120 else origin
    difference = old - destination
    residual = math.copysign(max(0, abs(difference)-max(0, gap/24-1)), difference)
    acclimated = destination + residual
    fatigue = np.r_[clock(hours, acclimated), abs(residual), abs(difference)*(gap < 36)]
    return recovery, workload, clock(hours, origin), fatigue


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
                    matrix[i] = home - away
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
