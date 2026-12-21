import numpy as np
import pandas as pd
import pytest

from scripts.nhl_reduced_inputs import MEMBERS, predictions


def example():
    dates = pd.date_range("2020-01-01", periods=600)
    data = pd.DataFrame(dict(year=[2019]*500+[2020]*100, home_win=np.arange(600)%2,
                             game_date=dates, nine=.55, reference=.6, half=.6, overall=.1))
    data[MEMBERS] = .53
    data.loc[::2, "discipline"] = .41
    return data


def test_unanimous_timing_and_no_target_outcomes():
    data = example()
    a, weights = predictions(data)
    assert list(weights) == [2020]
    np.testing.assert_allclose(a.twelve.iloc[:500], .55)
    assert (a.twelve.iloc[501::2] == .55).all()
    assert (a.twelve.iloc[500::2] != .55).all()
    data.loc[500:, "home_win"] = 1
    data.loc[500:, "reference"] = .1
    b, _ = predictions(data)
    pd.testing.assert_frame_equal(a[["twelve", "power"]], b[["twelve", "power"]])


def test_missing_mandatory_inputs_are_rejected():
    data = example()
    data.loc[503, "slow_credit"] = np.nan
    with pytest.raises(ValueError):
        predictions(data)
