"""Season-specific hockey ratings and schedule features, observed strictly before each game."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

SEASON = ["season_goals", "season_shots", "finishing", "stopping", "season_form"]
TRIPS = ["home_return", "away_trip", "home_travel_b2b", "away_travel_b2b", "same_rink", "rematch"]


@dataclass
class State:
    games: int = 0
    goals: float = 0
    shots: float = 0
    goals_for: int = 0
    shots_for: int = 0
    goals_against: int = 0
    shots_against: int = 0
    wins: float = 0
    road: int = 0
    last_day: int = 0
    opponent: int = 0
    rink: int = 0

    def strength(self):
        return np.array(
            [
                self.goals,
                self.shots,
                (self.goals_for - 0.10 * self.shots_for) / (450 + self.shots_for),
                (0.10 * self.shots_against - self.goals_against) / (450 + self.shots_against),
                self.wins,
            ]
        )

    def update(self, day, opp, home, away, gf, ga, sf, sa, changes):
        self.games += 1
        self.goals += changes[0]
        self.shots += changes[1]
        self.wins += changes[2]
        self.goals_for += gf
        self.shots_for += sf
        self.goals_against += ga
        self.shots_against += sa
        self.road = min(4, self.road + 1) if away else 0
        self.last_day, self.opponent, self.rink = day, opp, home


def season_features(games, fixtures=None):
    states = defaultdict(State)
    year = None
    previous = 0
    rows = []

    def snapshot(g):
        day = g.game_date.toordinal()
        h, a = states[g.home_team_id], states[g.away_team_id]
        if h is a or max(h.last_day, a.last_day) >= day:
            raise ValueError("Repeated team on date")
        diff = h.strength() - a.strength()
        rows.append(
            [
                g.game_id,
                *diff,
                h.road,
                a.road,
                int(h.last_day == day - 1 and h.rink != g.home_team_id),
                int(a.last_day == day - 1 and a.rink != g.home_team_id),
                int(a.rink == g.home_team_id),
                int(h.opponent == g.away_team_id and a.opponent == g.home_team_id),
            ]
        )
        return h, a, diff

    for g in games.itertuples():
        day = g.game_date.toordinal()
        if day < previous:
            raise ValueError("Results out of order")
        previous = day
        if year != g.year:
            states.clear()
            year = g.year
        h, a, diff = snapshot(g)
        gf, ga = g.home_goal_count, g.away_goal_count
        sf, sa = g.home_shots_on_goal_total, g.away_shots_on_goal_total
        # Learn faster after a roster reset, then discount short runs.
        rate = 0.04 + 0.085 / (1 + min(h.games, a.games) / 6)
        changes = rate * np.array(
            [
                max(-4, min(4, gf - ga)) - 0.25 - diff[0],
                max(-22, min(22, sf - sa)) - 1.5 - diff[1],
                int(gf > ga) - 0.54 - diff[4],
            ]
        )
        h.update(day, g.away_team_id, g.home_team_id, False, gf, ga, sf, sa, changes)
        a.update(day, g.home_team_id, g.home_team_id, True, ga, gf, sa, sf, -changes)
    if fixtures is not None:
        for g in fixtures.itertuples():
            if g.game_date.toordinal() <= previous or g.year != year:
                raise ValueError("Fixture outside season or before ratings cutoff")
            snapshot(g)
    return pd.DataFrame(rows, columns=["game_id", *SEASON, *TRIPS]).set_index(
        "game_id", verify_integrity=True
    )
