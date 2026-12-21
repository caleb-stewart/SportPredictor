import pandas as pd
import pytest

from scripts.nhl_season_transfer import design, opening


def test_earlier_dates_only_and_annual_reset():
    rows = pd.DataFrame(dict(game_id=[2,1,3,4,5,6], year=[2025]*3+[2026]*3,
                             game_date=[1,1,2,3,4,5], home_win=[1,1,0,0,1,0],
                             likelihood=.5,twelve=.4,twelve_combined=.6,half=.49)).set_index("game_id")
    data = design(rows)
    assert list(data.weight.iloc[:4]) == pytest.approx([.5,.5,2.25/3.25,.5])
    assert list(data.twelve_increasing.iloc[:2]) == pytest.approx([.4,.4])
    assert data.twelve_decreasing.iloc[3] == pytest.approx(.6)
    result = opening(rows, 2)
    assert result[2025]["correct"]["twelve_combined"] == [2,0,2]
    rows.loc[1, "home_win"] = 0
    result = opening(rows, 1)
    assert result[2025]["correct"]["twelve_combined"] == [0,1,1]
    with pytest.raises(ValueError):
        design(rows.iloc[::-1])
