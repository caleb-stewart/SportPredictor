import numpy as np
import pandas as pd

from scripts.nhl_split_strategy import combine


def test_routing_considers_preceding_seasons_only():
    rng = np.random.default_rng(1)
    n = 900
    dates = pd.date_range("2021-01-01", periods=n)
    frame = pd.DataFrame(dict(game_date=dates, year=dates.year, home_win=rng.integers(2, size=n),
                              likelihood=.6, timing=.4, vote=.52, pooled=.47, conditional=.51,
                              split=rng.random(n)<.5))
    a = frame.copy()
    _, initial = combine(a)
    frame.loc[frame.year == 2023, "home_win"] = 1-frame.loc[frame.year == 2023, "home_win"]
    _, modified = combine(frame)
    assert initial == modified and 2023 in initial
    np.testing.assert_array_equal(a.adaptive, frame.adaptive)
    assert frame.loc[frame.split, "pooled_full"].eq(.47).all()
    assert frame.loc[~frame.split, "pooled_full"].eq(.4).all()
