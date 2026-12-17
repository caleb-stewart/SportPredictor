import numpy as np
import pandas as pd
import pytest

from services.elo_paths import POINT, SLOW_K, paths
from services.hockey_ratings import alternative
from tests.test_offseason import schedule


def test_paths_and_future_fixture_do_not_use_actual_scores():
    g = schedule()
    params = {"slow": (SLOW_K, 0.5), "reset": (20, 0)}
    baseline = paths(g, params)
    np.testing.assert_allclose(baseline.slow * POINT, alternative(g).slow_win, atol=1e-12)
    assert baseline.loc[8, "reset"] == 0
    fixture = g.iloc[-1:].copy()
    fixture.home_win = 0
    pd.testing.assert_frame_equal(paths(g.iloc[:-1], params, fixture), baseline)
    with pytest.raises(ValueError, match="future"):
        paths(g, params, fixture)
    with pytest.raises(ValueError, match="parameters"):
        paths(g, {"bad": (0, 1.1)})
    g.loc[1, "game_date"] = g.loc[0, "game_date"]
    with pytest.raises(ValueError, match="Ambiguous"):
        paths(g, params)
