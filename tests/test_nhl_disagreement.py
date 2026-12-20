import numpy as np
import pandas as pd
import pytest

from scripts.nhl_disagreement import METHODS, MODELS, diagnostic, predict


def test_prior_only_combinations_and_unanimous_picks():
    n = 850
    rng = np.random.default_rng(67)
    frame = pd.DataFrame(rng.uniform(.2, .8, size=(n, len(MODELS))), columns=MODELS)
    frame["home_win"] = rng.integers(2, size=n)
    frame["game_date"] = pd.date_range("2017-01-01", periods=n)
    frame["year"] = frame.game_date.dt.year
    frame.loc[n-2, MODELS] = .8
    frame.loc[n-1, MODELS] = .2
    before = frame.copy()
    weights = predict(before)
    for annual in weights.values():
        assert sum(annual[2019]) == pytest.approx(1.)
        assert min(annual[2019]) >= 0
    frame.loc[frame.year == 2019, "home_win"] = 1-frame.home_win
    predict(frame)
    pd.testing.assert_frame_equal(before[METHODS], frame[METHODS])
    stats = diagnostic(frame)
    assert stats["split"] + stats["unanimous_hits"] + stats["unanimous_errors"] == n
    assert stats["needed_on_split"] == 527 - stats["unanimous_hits"]
    assert (frame.loc[n-2, METHODS] > .5).all()
    assert (frame.loc[n-1, METHODS] < .5).all()
    frame.loc[0, "v4"] = np.nan
    with pytest.raises(ValueError):
        predict(frame)
