"""Alternate Elo step sizes in conventional rating points, with offseason retention."""

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.special import expit

POINT = np.log(10) / 400
SLOW_K = 0.055 / POINT


def paths(games, settings, fixtures=None):
    if (
        games.empty
        or not settings
        or not games.game_date.is_monotonic_increasing
        or games.game_id.duplicated().any()
    ):
        raise ValueError("Invalid rating history")
    factors = np.array(list(settings.values()), dtype=float)
    if (
        not np.isfinite(factors).all()
        or np.any(factors[:, 0] <= 0)
        or np.any((factors[:, 1] < 0) | (factors[:, 1] > 1))
    ):
        raise ValueError("Invalid rating parameters")
    state = defaultdict(lambda: np.zeros(len(settings)))
    rows = []
    seen = {}
    ids = set(games.game_id)

    def observe(g):
        h, a = g.home_team_id, g.away_team_id
        if h == a or g.game_date in (seen.get(h), seen.get(a)):
            raise ValueError("Ambiguous schedule")
        seen[h] = seen[a] = g.game_date
        delta = state[h] - state[a]
        rows.append([g.game_id, *delta])
        return delta

    year = None
    for g in games.itertuples():
        if year != g.year:
            for r in state.values():
                r *= factors[:, 1]
            year = g.year
        edge = observe(g)
        move = factors[:, 0] * (g.home_win - expit(POINT * (edge + 35)))
        state[g.home_team_id] += move
        state[g.away_team_id] -= move
    if fixtures is not None:
        if (
            fixtures.game_date.nunique() != 1
            or games.game_date.max() >= fixtures.game_date.min()
            or not fixtures.year.eq(year).all()
            or fixtures.game_id.duplicated().any()
            or ids.intersection(fixtures.game_id)
        ):
            raise ValueError("Invalid future fixtures")
        for g in fixtures.itertuples():
            observe(g)
    return pd.DataFrame(rows, columns=["game_id", *settings]).set_index("game_id")
