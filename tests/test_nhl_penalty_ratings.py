import numpy as np
import pandas as pd
import pytest

from scripts.nhl_penalty_ratings import replay
from services.nhl_penalty_ratings import advance, features, initial, season


def test_evening_results_cannot_affect_earlier_or_same_day_games():
    games = pd.DataFrame(dict(game_date=pd.date_range("2024-01-01", periods=15), year=2023,
                              home_team_id=1, away_team_id=2))
    data = {i: [[2, 1, 1], [5, 1, 3]] for i in range(15)}
    _, first, ready = replay(games, data)
    assert not ready[:5].any() and ready[5:].all()
    assert first[5, 0] > 0
    data[11] = [[5, 3, 0], [0, 0, 0]]
    _, second, _ = replay(games, data)
    np.testing.assert_array_equal(first[:12], second[:12])
    assert second[12, 0] < first[12, 0]
    with pytest.raises(ValueError):
        replay(games.iloc[::-1], data)


def test_commit_and_draw_are_opposite_and_carry_over():
    state = initial()
    season(state, 2023)
    advance(state, 1, 2, [[1, 1, 0], [5, 2, 1]])
    a = features(state, 1, 2)[0]
    assert a[4] < 0 < a[5]
    season(state, 2024)
    assert features(state, 1, 2)[0][4] == pytest.approx(a[4] / 2)
