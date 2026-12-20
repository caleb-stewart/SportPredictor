import numpy as np
import pandas as pd
import pytest

from scripts.nhl_preseason_strength import inputs, predict, table


def test_extract_only_designated_point_column():
    row = "<tr><td>Ottawa Senators*</td><td>90.5 (O -110)</td><td>120</td></tr>"
    assert table("<table><tr></tr>"+row+"</table>", 0, 1) == {"OTT": 90.5}
    with pytest.raises(ValueError):
        table("<table><tr></tr>"+row+row+"</table>", 0, 1)


def test_published_on_game_day_cannot_contribute():
    dates = pd.date_range("2021-01-13", periods=3)
    frame = pd.DataFrame(dict(year=2020, game_date=dates, home_team="BOS", away_team="BUF",
                              home_win=[0, 0, 1], likelihood=.4))
    n, prior, ready = inputs(frame, {2020: {"BOS": 1.2, "BUF": 1.}})
    np.testing.assert_array_equal(n, [0, 1, 2])
    a = predict(frame, "likelihood", n, prior, ready)
    assert a.heavy.iloc[0] == .4 and a.heavy.iloc[1] > a.heavy.iloc[2] > .4
    assert a.learned.eq(.4).all()
