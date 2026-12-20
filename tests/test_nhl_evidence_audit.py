import numpy as np
import pandas as pd
import pytest

from scripts.nhl_evidence_audit import MODELS, forecast, reliability


def test_annual_fit_cannot_see_current_labels():
    rng = np.random.default_rng(22)
    dates = pd.date_range("2022-01-01", periods=1200)
    frame = pd.DataFrame(dict(year=dates.year, game_date=dates, home_win=rng.integers(2, size=len(dates))))
    for name in ["likelihood", "reference", "quality", "overall", "standalone", "production", "retained"]:
        frame[name] = rng.uniform(.3, .7, size=len(frame))
    first = forecast(frame)
    last = frame.year.eq(2025)
    frame.loc[last, "home_win"] = 1-frame.loc[last, "home_win"]
    np.testing.assert_array_equal(first[MODELS], forecast(frame)[MODELS])
    frame.loc[0, "overall"] = np.nan
    with pytest.raises(ValueError):
        forecast(frame)


def test_reliability_blocks_keep_all_games_and_round_up():
    data = pd.DataFrame(dict(game_date=pd.date_range("2026-01-01", periods=101),
                             home_win=[1]*62+[0]*39, reference=.6))
    stats = reliability(data, ["reference"])["reference"]
    assert stats["games"] == 101 and stats["shortfall"] == 1
    assert stats["low"] < .62 < stats["high"]
    with pytest.raises(ValueError):
        reliability(data.iloc[:14], ["reference"])
