"""Pregame turnover, inherited team strength, and rolling home advantage for offline studies."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from services.player_strength import final_roster

POLICIES = (
    "reference",
    "reset",
    "quarter",
    "three_quarters",
    "fade10",
    "turnover",
    "turnover_fade10",
    "relative",
    "fade20",
)


def checked_roster(g, box, league):
    """Require matching team and player identities. A shootout may credit the deciding goal."""
    if not box:
        return None, "missing"
    if box["league"] != league:
        return None, "league"
    lineup = final_roster(g, box)
    if not lineup:
        return None, "lineup"
    credits = []
    for s, opp in (("home", "away"), ("away", "home")):
        credits.append(getattr(g, s + "_goal_count") - sum(p["goals"] for p in box[s]["skaters"]))
        if sum(p["shots"] for p in box[s]["goalies"]) > getattr(g, opp + "_shots_on_goal_total"):
            return None, "shots"
    if credits != [0, 0] and not (
        credits in ([0, 1], [1, 0]) and g.home_goal_count - g.away_goal_count == credits[0] - credits[1]
    ):
        return None, "goals"
    return {s: frozenset(lineup[s][0]) for s in ("home", "away")}, "valid"


def returning_share(last, opening):
    # Use only the scheduled final eight and opening three games, never search
    # farther back for a convenient complete set. No imputations for missing IDs.
    if len(last) != 8 or len(opening) != 3:
        return None
    prior = [r for r in last if r]
    current = [r for r in opening if r]
    if len(prior) < 6 or len(current) < 2:
        return None
    counts = Counter(pid for roster in prior for pid in roster)
    regular = {p for p, n in counts.items() if n * 2 >= len(prior)}
    if not regular:
        return None
    return sum(len(r & regular) for r in current) / sum(map(len, current))


@dataclass
class Team:
    end: np.ndarray = field(default_factory=lambda: np.zeros(3))
    updates: np.ndarray = field(default_factory=lambda: np.zeros((len(POLICIES), 3)))
    last: list = field(default_factory=list)
    current: list = field(default_factory=list)
    retained: float | None = None
    year: int | None = None

    def start(self, year):
        if self.year == year:
            return
        self.end = 0.5 * self.end + self.updates[0]
        self.updates.fill(0)
        self.last = self.current[-8:] if self.year == year - 1 else []
        self.current = []
        self.retained = None
        self.year = year

    def ratings(self, previous_mean):
        # Each experiment starts from the exact same previous V4 year-end
        # strength. Fade only the inherited portion, never this year's updates.
        share = self.retained if self.retained is not None else 1.0
        fade = 2 ** (-len(self.current) / 10)
        relative = 0.5
        if self.retained is not None and previous_mean is not None:
            relative += 0.5 * (self.retained - previous_mean)
        fractions = np.array(
            [0.5, 0.0, 0.25, 0.75, 0.5 * fade, 0.5 * share, 0.5 * share * fade, relative, 0.5 * fade**0.5]
        )
        return self.updates + fractions[:, None] * self.end

    def finish(self, delta, roster):
        self.updates += delta
        self.current.append(roster)
        if len(self.current) == 3:
            self.retained = returning_share(self.last, self.current)


def replay_ratings(games, rosters):
    if games.game_id.duplicated().any() or not games.game_date.is_monotonic_increasing:
        raise ValueError("Expected ordered, unique games")
    states = defaultdict(Team)
    out = []
    previous = year = None
    previous_mean = None
    seen = set()
    for g in games.itertuples():
        if g.game_date != previous:
            seen.clear()
            previous = g.game_date
        ids = {g.home_team_id, g.away_team_id}
        if len(ids) != 2 or ids & seen:
            raise ValueError("Ambiguous same-day fixture")
        seen.update(ids)
        if g.year != year:
            shares = [t.retained for t in states.values() if t.year == g.year - 1 and t.retained is not None]
            previous_mean = float(np.mean(shares)) if len(shares) >= 10 else None
            year = g.year
        h, a = states[g.home_team_id], states[g.away_team_id]
        for t in (h, a):
            t.start(g.year)
        rating = h.ratings(previous_mean) - a.ratings(previous_mean)
        out.append([g.game_id, len(h.current), len(a.current), h.retained, a.retained, *rating.ravel()])
        expected = 1 / (1 + 10 ** (-(rating[:, 0] + 35) / 400))
        gd = np.clip(g.home_goal_count - g.away_goal_count, -4, 4)
        sd = np.clip(g.home_shots_on_goal_total - g.away_shots_on_goal_total, -22, 22)
        delta = np.column_stack(
            [
                20 * (g.home_win - expected),
                0.035 * (gd - 0.25 - rating[:, 1]),
                0.055 * (sd - 1.5 - rating[:, 2]),
            ]
        )
        lineup = rosters.get(g.game_id, {})
        h.finish(delta, lineup.get("home"))
        a.finish(-delta, lineup.get("away"))
    cols = ["game_id", "home_games", "away_games", "home_share", "away_share"]
    cols.extend(f"{p}_{col}" for p in POLICIES for col in ("elo", "goals", "shots"))
    return pd.DataFrame(out, columns=cols).set_index("game_id")


def adjust_home(frame, reference):
    """Estimate home advantage drift after adjusting for matchup strength."""
    past = deque()
    residual = variance = 0.0
    out = pd.Series(index=frame.index, dtype=float)
    for day, rows in frame.groupby("game_date", sort=True):
        while past and (day - past[0][0]).days > 365:
            _, r, v = past.popleft()
            residual -= r
            variance -= v
        # One regularized logit intercept step with a 400-even-game prior.
        p = rows[reference]
        out.loc[rows.index] = expit(logit(p) + residual / (variance + 100.0))
        r = float((rows.home_win - p).sum())
        v = float((p * (1 - p)).sum())
        past.append((day, r, v))
        residual += r
        variance += v
    return out
