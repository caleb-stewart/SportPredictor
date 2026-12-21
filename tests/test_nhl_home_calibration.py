import numpy as np
import pandas as pd
import pytest

from scripts.nhl_home_calibration import calibrate


def sample():
    return pd.DataFrame(dict(game_date=pd.date_range("2020-10-01", periods=150).repeat(2),
                             year=2020, home_team_id=[1, 3]*150, away_team_id=[2, 4]*150,
                             home_win=0, p=.52))


def test_updates_only_after_all_games_on_a_date():
    data = sample()
    old = calibrate(data, "p")
    data.loc[141:, "home_win"] = 1
    new = calibrate(data, "p")
    pd.testing.assert_frame_equal(old.iloc[:142], new.iloc[:142])
    np.testing.assert_allclose(old.iloc[:100], .52)
    assert (old.iloc[-1] < new.iloc[-1]).all()


def test_close_and_season_adjustments_have_limited_scope():
    data = sample()
    data.loc[240:, "year"] = 2021
    data.loc[240:, "p"] = .70
    out = calibrate(data, "p")
    np.testing.assert_allclose(out.season.iloc[240:], .70)
    np.testing.assert_allclose(out.close.iloc[240:], .70)
    assert (out.league.iloc[240:] < .70).all()
    data.loc[241, "home_team_id"] = 1
    with pytest.raises(ValueError):
        calibrate(data, "p")
