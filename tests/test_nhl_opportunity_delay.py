import numpy as np
import pandas as pd
import pytest

from scripts.nhl_opportunity_delay import pooled, shifts


def test_twelve_reuses_timing_only_on_agreement():
    values = pd.DataFrame({"a":[.6, .6, .2], "b":[.5, .4, .1]})
    spec = dict(members=["a","b"], weights={"2026":[1., 0.]})
    np.testing.assert_allclose(pooled(values, [.7,.7,.3], spec), [.7,.6,.3])
    with pytest.raises(ValueError):
        pooled(values[["b","a"]], [.7,.7,.3], spec)
    with pytest.raises(ValueError):
        pooled(values.assign(b=np.nan), [.7,.7,.3], spec)


def test_only_past_seasons_enter_delay_fit():
    rows = pd.DataFrame(dict(year=[2025]*510+[2026]*2, home_win=1, likelihood=.5,
                             game_date=pd.date_range("2025-01-01", periods=512)))
    ready = np.ones(len(rows), bool)
    ready[-1] = False
    features = np.linspace(-1,2,len(rows))[:, None]
    q = rows.iloc[-2:]
    result = shifts(rows, features, ready, "likelihood", q)
    assert result[0] > 0 and result[1] == 0
    rows.loc[510:, "home_win"] = 0
    np.testing.assert_array_equal(result, shifts(rows, features, ready, "likelihood", q))
    with pytest.raises(ValueError):
        shifts(rows, features, ready, "likelihood", q.assign(game_date=rows.game_date.min()))
