import numpy as np
import pandas as pd
import pytest

from scripts.nhl_season_robustness import predict, fit


def test_complementary_errors_cancel():
    residuals = np.array([.2, -.2])
    loss = np.outer(residuals, residuals)
    weights = fit(np.stack([loss]*3))
    for name in ("equal", "mean", "worst", "regret"):
        np.testing.assert_allclose(weights[name], [.5, .5], atol=1e-6)
    np.testing.assert_allclose(weights["single"], [1, 0])


def test_minimax_regret_protects_against_a_rare_reversal():
    loss = np.diag([.16, 0])
    weights = fit(np.stack([loss, loss, loss, loss[::-1, ::-1]]))
    np.testing.assert_allclose(weights["regret"], [.5, .5], atol=1e-6)
    assert weights["mean"][0] < .3
    assert weights["worst"][0] > .9


def test_target_season_outcomes_do_not_set_weights():
    frame = pd.DataFrame(dict(year=[2015, 2016, 2017, 2018, 2018], home_win=[1, 0, 1, 0, 1],
                              a=[.5]*5, b=[.8, .2, .8, .2, .8]))
    a, wa = predict(frame, ["a", "b"])
    assert (a.iloc[:3] == .5).all().all()
    assert a.single.iloc[3] == .2
    frame.loc[3:, "home_win"] = [1, 0]
    b, wb = predict(frame, ["a", "b"])
    assert wa == wb
    pd.testing.assert_frame_equal(a, b)
    frame.loc[3, "a"] = np.nan
    with pytest.raises(ValueError):
        predict(frame, ["a", "b"])
