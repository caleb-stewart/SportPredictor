"""Online alternatives to fixed-step Elo for private pregame research."""

from collections import defaultdict, deque
from math import sqrt

import numpy as np
import pandas as pd
from scipy.special import expit

SPEEDS = np.array([0.055, 0.115, 0.23])
DYNAMIC = [
    "slow_win",
    "standard_win",
    "fast_win",
    "slow_margin",
    "standard_margin",
    "fast_margin",
    "uncertain",
]
PAIR = ["pair_surprise", "pair_margin"]
TREND = ["trend_goals", "trend_shots", "trend_win"]
MEAN = ["mean_goals", "mean_shots", "mean_win"]
HOME = 35 * np.log(10) / 400


def gradient(edge, margin):
    """Ordered logistic score for wins/losses by one, two or at least three."""
    if margin == 0:
        raise ValueError("Expected a decided game")
    bounds = (-np.inf, -1.4, -0.7, 0.0, 0.7, 1.4, np.inf)
    i = min(5, 2 + margin) if margin > 0 else max(0, 3 + margin)
    return expit(bounds[i] - edge) + expit(bounds[i + 1] - edge) - 1


def alternative(games):
    if games.game_id.duplicated().any() or not games.game_date.is_monotonic_increasing:
        raise ValueError("Unordered or duplicate games")
    rows = []
    ratings = defaultdict(lambda: np.zeros(7))
    var = defaultdict(lambda: 0.25)
    match = defaultdict(lambda: np.zeros(2))
    form = defaultdict(lambda: deque(maxlen=3))
    season = None
    seen = {}
    for g in games.itertuples():
        h, a = g.home_team_id, g.away_team_id
        # No results can influence other teams except the two that played.
        if h == a or g.game_date in (seen.get(h), seen.get(a)):
            raise ValueError("Conflicting same-day fixtures")
        seen[h] = seen[a] = g.game_date
        if season != g.year:
            for team, r in ratings.items():
                r *= 0.5
                var[team] = var[team] * 0.25 + 0.15
            for r in match.values():
                r *= 0.35
            form.clear()
            season = g.year
        key = min(h, a), max(h, a)
        sign = 1 if h < a else -1
        edge = ratings[h] - ratings[a]
        pair = match[key] * sign
        scale = sqrt(1 + np.pi * (var[h] + var[a]) / 8)
        edge[-1] /= scale
        trend = np.zeros(3)
        mean = np.zeros(3)
        if len(form[h]) == len(form[a]) == 3:
            diff = np.array(form[h]) - np.array(form[a])
            trend = (diff[2] - diff[0]) / 2
            mean = diff.mean(axis=0)
        rows.append([g.game_id, *edge, *pair, *trend, *mean])

        gd = int(g.home_goal_count - g.away_goal_count)
        sd = g.home_shots_on_goal_total - g.away_shots_on_goal_total
        win = gd > 0
        residual = win - expit(edge[:3] + HOME)
        step = np.r_[SPEEDS * residual, SPEEDS * gradient(edge[3:6] + HOME, gd)]
        p = expit(edge[-1] + HOME / scale)
        innovation = 1 + p * (1 - p) * (var[h] + var[a])
        for team, direction in ((h, 1), (a, -1)):
            ratings[team][:6] += direction * step
            v = var[team]
            ratings[team][-1] += direction * v * (win - p) / innovation
            var[team] = v - v * v * p * (1 - p) / innovation + 0.004
            form[team].append(direction * np.array([gd - 0.25, sd - 1.5, win - 0.54]))
        match[key] = 0.75 * match[key] + sign * np.array(
            [residual[1], np.clip(gd, -4, 4) - 0.25 - 1.4 * edge[1]]
        )
    return pd.DataFrame(rows, columns=["game_id", *DYNAMIC, *PAIR, *TREND, *MEAN]).set_index("game_id")
