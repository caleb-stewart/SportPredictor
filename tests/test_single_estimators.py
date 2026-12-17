import numpy as np
import pandas as pd
import pytest

from scripts.single_estimators import KINDS, fit_predict, plans


@pytest.mark.parametrize("kind", KINDS)
def test_estimators_use_past_labels_only(kind):
    rng = np.random.default_rng(10)
    train = pd.DataFrame(rng.normal(size=(220, 3)), columns=["a", "b", "c"])
    train["margin_target"] = train.a + train.b + rng.normal(size=len(train))
    train["home_win"] = train.margin_target.gt(0).astype(int)
    test = train.iloc[:5].copy()

    def forecast():
        return fit_predict("example__" + kind, train, test, ["a", "b", "c"])

    before = forecast()
    assert np.all((before > 0) & (before < 1))
    test["home_win"] = 1 - test.home_win
    test["margin_target"] *= -1
    np.testing.assert_array_equal(before, forecast())


def test_no_labels_in_estimator_inputs():
    for league in ("nhl", "whl"):
        for cols in plans(league).values():
            assert not set(cols).intersection(["home_win", "margin_target", "year", "game_date"])
