"""Roster deltas using earlier team games. Never read target-game statistics to price players."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SIGNALS = ["attack", "suppression", "net"]
SCALES = np.array([0.3, 0.03, 0.5])
SIDES = ["home", "away"]


@dataclass
class History:
    skaters: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=50)))
    goalies: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=35)))
    teams: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=8)))

    def update(self, g, box):
        day = g.game_date.toordinal()
        for side, opp in (("home", "away"), ("away", "home")):
            tid = getattr(g, side + "_team_id")
            if box is None:
                self.teams[tid].append(None)
                continue
            team = box[side]
            starter = next(p["id"] for p in team["goalies"] if p["starter"])
            roster = [p["id"] for p in team["skaters"]]
            self.teams[tid].append((roster, starter))
            # Team shots conceded when dressed, not a player's on-ice attribution.
            shots = getattr(g, opp + "_shots_on_goal_total")
            for p in team["skaters"]:
                self.skaters[p["id"]].append((day, p["goals"] + 0.5 * p["assists"], shots))
            for p in team["goalies"]:
                if p["shots"] > 0:
                    self.goalies[p["id"]].append((day, p["shots"], p["saves"]))

    def goalie_rate(self, pid, day):
        items = [x for x in self.goalies.get(pid, ()) if 0 < day - x[0] <= 365]
        shots = sum(x[1] for x in items)
        return (sum(x[2] for x in items) - 0.9 * shots) / (400 + shots)

    def changes(self, team, day, roster, starter):
        past = self.teams.get(team, ())
        if len(past) != 8 or None in past:
            return None
        expected = Counter(p for lineup, _ in past for p in lineup)
        # Center on a replacement player and regress small samples. Weight by
        # difference between today's availability and the recent dressing rate.
        attack = defense = 0.0
        for pid in sorted(set(roster) | set(expected)):
            delta = float(pid in roster) - expected[pid] / len(past)
            if not delta:
                continue
            prior = [x for x in self.skaters.get(pid, ()) if 0 < day - x[0] <= 365]
            n = len(prior)
            attack += delta * (sum(x[1] for x in prior) - 0.30 * n) / (n + 15)
            defense += delta * sum(30 - x[2] for x in prior) / (n + 30)
        rotation = np.mean([self.goalie_rate(pid, day) for _, pid in past])
        net = 30 * (self.goalie_rate(starter, day) - rotation)
        return np.array([attack, defense, net])

    def margin(self, g, lineups):
        values = []
        for side in SIDES:
            skaters, starter = lineups[side]
            if (
                not starter
                or not 16 <= len(skaters) <= 20
                or not all(skaters)
                or len(set(skaters)) != len(skaters)
            ):
                return None
            estimate = self.changes(getattr(g, side + "_team_id"), g.game_date.toordinal(), skaters, starter)
            if estimate is None:
                return None
            values.append(estimate)
        return values[0] - values[1]


def final_roster(game, box):
    if box["game_date"] != game.game_date.date().isoformat() or box["game_id"] != game.game_id:
        return None
    lineup = {}
    players = set()
    for side in SIDES:
        team = box[side]
        if team["id"] != getattr(game, side + "_team_id"):
            return None
        starters = [p["id"] for p in team["goalies"] if p["starter"]]
        skaters = [p["id"] for p in team["skaters"]]
        ids = skaters + [p["id"] for p in team["goalies"]]
        if (
            len(starters) != 1
            or not 16 <= len(skaters) <= 20
            or not all(ids)
            or len(set(ids)) != len(ids)
            or players.intersection(ids)
        ):
            return None
        if any(not 0 <= p["saves"] <= p["shots"] for p in team["goalies"]):
            return None
        if any(min(p["goals"], p["assists"]) < 0 for p in team["skaters"]):
            return None
        players.update(ids)
        lineup[side] = (skaters, starters[0])
    return lineup


def reconstruct(games, boxes):
    state = History()
    rows = []
    coverage = Counter()
    year = None
    if not games.game_date.is_monotonic_increasing or games.game_id.duplicated().any():
        raise ValueError("Expected unique games in date order")
    for _, group in games.groupby("game_date", sort=False):
        pending = []
        for g in group.itertuples():
            if g.year != year:
                state.teams.clear()
                year = g.year
            box = boxes.get(g.game_id)
            lineup = final_roster(g, box) if box else None
            if not lineup:
                coverage["invalid" if box else "missing"] += 1
                pending.append((g, None))
                continue
            coverage["usable"] += 1
            margin = state.margin(g, lineup)
            if margin is not None:
                rows.append([g.game_id, *margin])
            pending.append((g, box))
        # A result cannot influence a second game on that date.
        for g, box in pending:
            state.update(g, box)
    return pd.DataFrame(rows, columns=["game_id", *SIGNALS]).set_index("game_id"), dict(coverage), state
