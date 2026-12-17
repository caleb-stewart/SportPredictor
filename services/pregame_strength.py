"""Forecast a rotation using earlier box scores, without target-day lineup hindsight."""

from collections import Counter
from math import comb

import numpy as np
import pandas as pd

from services.offseason import checked_roster
from services.player_strength import SIDES, History
from services.skater_value import scoring_box

SKATERS = ["production", "depth", "suppression", "familiarity"]
GOALIES = ["rotation_saves", "workload"]
PLAYERS = SKATERS + GOALIES


def project(state, team, day):
    # Slots inferred from the preceding eight scheduled games, including gaps.
    recent = [(i, v) for i, v in enumerate(reversed(state.teams[team])) if v]
    if len(recent) < 5:
        return None
    weights = Counter()
    starts = Counter()
    rosters = []
    for age, (roster, starter) in recent:
        rosters.append(set(roster))
        for pid in roster:
            weights[pid] += 0.8**age
        played_yesterday = any(d == day - 1 for d, _, _ in state.goalies.get(starter, ()))
        starts[starter] += 0.9**age * (0.25 if played_yesterday else 1)
    total = weights.total()
    production = defense = 0.0
    contributions = []
    for pid, mass in sorted(weights.items()):
        history = [r for r in state.skaters[pid] if 0 < day - r[0] <= 365]
        # Shrink toward a neutral skater, standardize lineup size.
        slots = 18 * mass / total
        points = slots * sum(r[1] - 0.30 for r in history) / (20 + len(history))
        contributions.append(points)
        production += points
        defense += slots * sum(30 - r[2] for r in history) / (40 + len(history))
    depth = production - sum(sorted(contributions, reverse=True)[:3])
    # Fraction of skater pairs from the most recent lineup also dressed together earlier.
    familiarity = sum(comb(len(rosters[0] & r), 2) for r in rosters[1:]) / (
        (len(rosters) - 1) * comb(len(rosters[0]), 2)
    )
    saves = workload = 0.0
    for pid, mass in sorted(starts.items()):
        share = mass / starts.total()
        saves += share * 30 * state.goalie_rate(pid, day)
        workload += share * sum(n for d, n, _ in state.goalies[pid] if 0 < day - d <= 7)
    return np.array([production, depth, defense / 18, familiarity, saves, workload])


def projections(games, boxes, league, fixtures=None):
    if games.empty or not games.game_date.is_monotonic_increasing or games.game_id.duplicated().any():
        raise ValueError("Invalid roster history")
    if fixtures is not None and (
        fixtures.empty
        or fixtures.game_date.nunique() != 1
        or fixtures.game_date.min() <= games.game_date.max()
        or fixtures.game_id.isin(games.game_id).any()
    ):
        raise ValueError("Fixtures must follow all results")
    state = History()
    season = None
    output = []
    pending = []
    previous = None
    seen = set()
    for frame, future in ((games, False), (fixtures, True)):
        if frame is None:
            continue
        for g in frame.itertuples():
            day = g.game_date.toordinal()
            if day != previous:
                for row, box in pending:
                    state.update(row, box)
                pending.clear()
                seen.clear()
                previous = day
            if g.year != season:
                state.teams.clear()
                season = g.year
            teams = [getattr(g, s + "_team_id") for s in SIDES]
            if teams[0] == teams[1] or seen.intersection(teams):
                raise ValueError("Ambiguous same-day schedule")
            seen.update(teams)
            if fixtures is None or future:
                home, away = [project(state, team, day) for team in teams]
                usable = home is not None and away is not None
                output.append([g.game_id, usable, *(home - away if usable else np.zeros(len(PLAYERS)))])
            if not future:
                box = boxes.get(g.game_id)
                ok = checked_roster(g, box, league)[0] and scoring_box(box)
                pending.append((g, box if ok else None))
    return pd.DataFrame(output, columns=["game_id", "usable", *PLAYERS]).set_index(
        "game_id", verify_integrity=True
    )
