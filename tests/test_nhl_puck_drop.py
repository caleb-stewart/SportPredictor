import numpy as np
import pandas as pd
import pytest

from scripts.nhl_puck_drop import design, effects


def test_exact_gap_across_dst_and_consecutive_overtime():
    previous = [(pd.Timestamp("2025-03-09T00:00Z"), 1, True)]
    gap, density, clock, _ = effects(1, 1, pd.Timestamp("2025-03-09T23:00Z"), previous)
    assert gap[0] == 1 and gap[4] == 1
    assert density[-1] == 1
    np.testing.assert_allclose(clock, 0)


def test_only_past_overtime_and_no_season_carryover():
    games = pd.DataFrame(dict(game_date=pd.date_range("2025-01-01", periods=4), year=[2024]*3+[2025],
                              time_start=["2025-01-0"+str(i)+"T22:00Z" for i in range(1, 5)],
                              period_ending="REG", home_team_id=[1, 3, 1, 1], away_team_id=[2, 4, 3, 3]))
    a, ready = design(games)
    assert ready.tolist() == [False, False, True, False]
    games.loc[2, "period_ending"] = "SO"
    b, _ = design(games)
    np.testing.assert_array_equal(a["joint"], b["joint"])
    games.loc[1, "period_ending"] = "OT"
    assert design(games)[0]["density"][2, -1] == -1
    games.loc[2, "time_start"] = "2025-01-01T21:00Z"
    with pytest.raises(ValueError):
        design(games)
