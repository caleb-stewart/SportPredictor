import numpy as np
import pandas as pd
import pytest

from scripts.league_gap import buckets, decompose, performance


def test_symmetric_mix_and_accuracy_add_to_actual_gap():
    data = pd.DataFrame({"v4": [0.5, 0.55, 0.6, 0.65, 0.7, 0.9], "home_win": [1, 0, 1, 0, 1, 0]})
    a = buckets(data, "v4")
    b = buckets(data.iloc[:5], "v4")
    assert a[4]["games"] == 2
    out = decompose(a, b)
    assert out["mix"] + out["within"] == pytest.approx(0.6 - 0.5)
    assert decompose(b, a)["total"] == pytest.approx(-out["total"])
    assert decompose(buckets(data.iloc[:2], "v4"), b) is None


def test_win_rate_blocks_do_not_include_short_seasons_or_game_61():
    data = pd.DataFrame(
        {
            "year": 2025,
            "game_date": pd.date_range("2025-10-01", periods=61),
            "game_id": np.arange(61),
            "home_team_id": 1,
            "away_team_id": 2,
            "home_win": [1] * 60 + [0],
        }
    )
    assert performance(data.iloc[:59]) is None
    assert performance(data)["correlation"] == pytest.approx(1)
    assert performance(data) == performance(data.iloc[:60])
