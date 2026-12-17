import numpy as np
import pandas as pd
import pytest

from scripts.training_targets import forecast_targets, predictions


def test_score_and_quality_targets_cannot_see_test_results():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(
        {
            "year": np.repeat([2019, 2020, 2021], 120),
            "game_date": pd.date_range("2019-01-01", periods=360),
            "pregame_goals": rng.normal(size=360),
        }
    )
    y = pd.DataFrame(
        rng.normal(size=(360, 7)),
        columns=["win", "goals", "shots", "convincing", "points", "quality", "even"],
    )
    with pytest.raises(ValueError, match="Insufficient"):
        forecast_targets(x, y.assign(quality=np.nan), 2020)
    y.loc[:10, ["quality", "even"]] = np.nan
    first = forecast_targets(x, y, 2020)
    y.loc[120:, :] = 9.0
    pd.testing.assert_frame_equal(first, forecast_targets(x, y, 2020))
    with pytest.raises(ValueError, match="Label"):
        forecast_targets(x.assign(goals=2), y, 2020)
    with pytest.raises(ValueError, match="Outcome"):
        predictions(x, y, ["home_win"], "nhl")
    with pytest.raises(ValueError, match="order"):
        forecast_targets(x, y.iloc[::-1], 2020)
