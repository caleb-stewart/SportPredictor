import pandas as pd
import pytest

from scripts.earlier_replay import forecast


def data():
    years = [2022] * 400 + [2023] * 400 + [2024] * 400 + [2025] * 400 + [2026] * 400
    frame = pd.DataFrame(
        {
            "year": years,
            "game_date": pd.to_datetime([f"{y}-12-01" for y in years]),
            "v4": 0.5,
            "season": 0.53,
            "home_win": [0, 1] * 1000,
            "age_prior": [-0.1, 0.1] * 1000,
            "plain_prior": 0.0,
            "usable": True,
        }
    )
    coverage = {y: {"valid_boxes": 400, "scheduled": 400} for y in set(years)}
    return frame, coverage


def test_longer_training_uses_only_complete_earlier_seasons():
    frame, coverage = data()
    coverage[2022]["valid_boxes"] = 300
    coverage[2026]["valid_boxes"] = 100
    frame.loc[1999, "usable"] = False
    pred, fits = forecast(frame, coverage)
    assert fits["v4_long"]["2025"]["years"] == [2023, 2024]
    assert fits["v4_short"]["2025"]["years"] == [2024]
    assert fits["season_long"]["2026"]["years"] == [2023, 2024, 2025]
    assert pred.loc[1999, "v4_long"] == 0.5 and pred.loc[1999, "season_short"] == 0.53
    assert pred.loc[1998, "v4_long"] < 0.5
    assert pred["v4_plain"].equals(frame.v4)
    frame.loc[frame.year >= 2025, "home_win"] = 0
    other, _ = forecast(frame, coverage)
    pd.testing.assert_series_equal(
        pred.loc[frame.year == 2025, "v4_long"], other.loc[frame.year == 2025, "v4_long"]
    )
    frame.loc[1000, "game_date"] = pd.Timestamp("2025-12-01")
    with pytest.raises(ValueError, match="training window"):
        forecast(frame, coverage)
