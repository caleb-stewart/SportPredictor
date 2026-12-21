import numpy as np
import pandas as pd
import pytest

from scripts.nhl_joint_evidence import compare, REFERENCE


def test_shared_calendar_weeks_and_distinct_probability_quality():
    frame = pd.DataFrame(dict(game_date=pd.date_range("2026-01-01", periods=9, freq="7D"),
                              home_win=[1, 0, 1]*3, alternative=.6))
    frame[REFERENCE] = .55
    result = compare(frame, ["alternative", REFERENCE])
    assert result.at["alternative", "correct"] == 6
    assert result.at["alternative", "games"] == 9
    assert result.at["alternative", "weeks"] == 9
    assert result.at["alternative", "brier"] < result.at[REFERENCE, "brier"]
    assert not result.at["alternative", "improved"]
    np.testing.assert_allclose(result[["gain_low", "gain_high"]], 0.)
    with pytest.raises(ValueError):
        compare(frame.iloc[:7], ["alternative", REFERENCE])
    frame.loc[3, "alternative"] = np.nan
    with pytest.raises(ValueError):
        compare(frame, ["alternative", REFERENCE])
