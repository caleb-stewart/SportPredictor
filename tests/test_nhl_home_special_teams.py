import numpy as np
import pandas as pd
import pytest

from scripts.nhl_home_special_teams import design, transform


def test_history_uses_only_earlier_boxes_and_preserves_missing_games():
    games = pd.DataFrame({"game_date": pd.date_range("2025-10-01", periods=9),
                          "year": 2025, "home_team_id": [1, 2, 1]*3, "away_team_id": [2, 1, 2]*3})
    history = {i: np.array([[1., 1, 300, 2, 1, 3000], [.5, 0, 200, 1, 1, 3000]])
               for i in range(9) if i != 3}
    a, ready = design(games, history)
    assert ready.tolist() == [False]*6 + [True]*3
    assert np.any(a["venue"][6])
    history[7][0] *= 2
    b, _ = design(games, history)
    for key in a:
        np.testing.assert_array_equal(a[key][:8], b[key][:8])
        assert np.any(a[key][8] != b[key][8])
    games.loc[7, "game_date"] = games.loc[6, "game_date"]
    with pytest.raises(ValueError, match="twice"):
        design(games, history)


def test_matchup_is_symmetric_and_handles_zero_power_plays():
    data = np.array([[[1., 2, 300], [0, 0, 0]], [[.5, 0, 120], [.3, 1, 250]]])
    np.testing.assert_allclose(transform(data), -transform(data[::-1]))
    np.testing.assert_array_equal(transform(data*0), np.zeros(6))
