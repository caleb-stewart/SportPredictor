import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from scripts.nhl_ice_time import effects, evaluate, windows


def test_daily_projections_exclude_today_and_skipped_boxes():
    games = pd.DataFrame({"year": 2023, "game_date": pd.date_range("2023-10-01", periods=5),
                          "home_team_id": [1, 1, 2, 2, 1], "away_team_id": [2, 2, 1, 1, 2]})
    slots, eligible = windows(games, [True, False, True, True, False])
    assert eligible.tolist() == [False, False, False, False, True]
    np.testing.assert_allclose(slots[4, 0].toarray()[-1], [1/3, 0, -1/3, -1/3, 0])
    with pytest.raises(ValueError):
        windows(games.assign(game_date=games.game_date.iloc[0]), [True]*5)


def test_no_ice_time_or_score_leakage():
    rng = np.random.default_rng(7)
    n = 620
    dates = pd.date_range(end="2016-03-15", periods=n)
    games = pd.DataFrame({"year": dates.year, "game_date": dates, "home_team_id": 1, "away_team_id": 2,
                          "home_score": rng.integers(5, size=n), "away_score": rng.integers(5, size=n),
                          "xg_for": rng.random(n), "xg_against": rng.random(n)})
    h, a = rng.random((2, n, 4))

    def estimate():
        groups = {"skater": (sparse.csr_matrix(h), sparse.csr_matrix(a)),
                  "team": (sparse.csr_matrix(h[:, :2]*0+1), sparse.csr_matrix(a[:, :2]*0))}
        return effects(games, groups, np.ones(n, dtype=bool))[0]["skater", 4]

    first = estimate()
    assert first.iloc[-1].abs().sum() > 0
    h[-2:] *= 0
    games.loc[n-2:, "home_score"] = 40
    pd.testing.assert_frame_equal(first.iloc[:-1], estimate().iloc[:-1])
    frame = pd.DataFrame({"year": [2023]*600 + [2024]*20, "home_win": rng.integers(2, size=n),
                          "likelihood": rng.uniform(.3, .7, size=n)})
    x = {"players": rng.random((n, 2))}
    before = evaluate(frame.copy(), x, np.ones(n, bool))
    frame.loc[600:, "home_win"] = 1 - frame.loc[600:, "home_win"]
    pd.testing.assert_series_equal(before.players, evaluate(frame, x, np.ones(n, bool)).players)
