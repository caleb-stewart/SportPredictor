import numpy as np
import pandas as pd
import pytest

from scripts.nhl_market_memory import METHODS, Rating, path


def frame():
    return pd.DataFrame(dict(year=2025, game_date=pd.date_range("2025-11-01", periods=10),
                             home_team_id=2, away_team_id=7, base=.51, quote=.70, home_win=0))


def test_only_prior_prices_count():
    games = frame()
    a = path(games)
    games.loc[4:, "quote"] = .20
    games["home_win"] = 1
    b = path(games)
    assert not a.ready.iloc[:3].any() and a.ready.iloc[3:].all()
    np.testing.assert_allclose(a[METHODS].iloc[:3], .51)
    np.testing.assert_allclose(a[METHODS].iloc[:5], b[METHODS].iloc[:5])
    assert (a[METHODS].iloc[-1] > b[METHODS].iloc[-1]).all()
    games["quote"] = np.nan
    np.testing.assert_allclose(path(games)[METHODS], .51)


def test_coverage_resets_each_year_and_no_repeated_dates():
    games = frame()
    games.loc[5:, "year"] = 2026
    games.loc[5:, "game_date"] += pd.Timedelta(days=365)
    assert path(games).ready.tolist() == [False]*3+[True]*2+[False]*3+[True]*2
    games.loc[1, "game_date"] = games.loc[0, "game_date"]
    with pytest.raises(ValueError, match="Ambiguous"):
        path(games)


def test_gaussian_paired_update_and_drift():
    r = Rating(3, .3, 120)
    z = np.array([[1., -1., 0.]])
    r.record(z, np.array([.4]))
    mean, confidence = r.contrast(z)
    target = .18/(.18+.18**2)
    assert confidence[0] == pytest.approx(target)
    assert mean[0] == pytest.approx(.4*target)
    r.drift(120, False)
    m, c = r.contrast(z)
    assert m == pytest.approx(.5*mean)
    assert c == pytest.approx(.25*confidence)
