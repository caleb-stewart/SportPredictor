import numpy as np
import pandas as pd
import pytest

from scripts.nhl_change_points import Change, PRECISION, design, surprises


def test_change_posterior_normalizes_and_tracks_control():
    model = Change()
    for i in range(20):
        model.update(-1 if i < 10 else 2)
        assert model.mass.sum() == pytest.approx(1.)
    recent, _, variance, control = model.summary()
    assert variance > 0 and recent > control
    assert control == pytest.approx(10/(PRECISION+20))
    original = model.summary()
    model.update(np.nan)
    np.testing.assert_equal(model.summary(), original)


def test_observations_do_not_enter_their_own_forecast():
    frame = pd.DataFrame(dict(year=np.repeat([2023, 2024], 620),
                              game_date=pd.date_range("2022-01-01", periods=1240),
                              home_team_id=2, away_team_id=3, likelihood=.55, home_win=1))
    data = np.random.default_rng(9).normal(size=(len(frame), 3))
    features = surprises(frame, data)
    assert np.isnan(features[:620, 1:]).all()
    before, ready = design(frame.iloc[-20:], features[-20:])
    assert not ready[:5].any() and ready[5:].all()
    data[-8:] += 100
    revised = surprises(frame, data)
    after, _ = design(frame.iloc[-20:], revised[-20:])
    for key in before:
        np.testing.assert_allclose(before[key][:-7], after[key][:-7])
    assert not np.allclose(before["chances"][-7:], after["chances"][-7:])
    with pytest.raises(ValueError):
        design(frame.iloc[:-21:-1], features[-20:])
