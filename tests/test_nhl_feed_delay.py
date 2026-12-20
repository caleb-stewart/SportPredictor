import numpy as np
import pandas as pd

from scripts.nhl_feed_delay import queries, team_features


def test_withholding_one_date_preserves_earlier_team_evidence():
    games = pd.DataFrame(dict(game_id=[1, 2, 3], year=2026, home_team_id=6, away_team_id=5,
                              game_date=pd.date_range("2026-12-01", periods=3)))
    q = queries(games.set_index("game_id").loc[[3]])
    quality = {1:np.array([1.20, .12]), 2:np.array([3.20, 1.12]), 3:np.array([99., 99.])}
    credit = {i:np.array([[float(i)]*10, [0.]*10]) for i in (1, 2, 3)}
    out = team_features(games, credit, quality, q)
    np.testing.assert_allclose(out.loc[-32], 0)
    np.testing.assert_allclose(out.loc[-31, ["xg_all", "xg_even", "shot_credit"]], [.11, 0, 1/9])
    np.testing.assert_allclose(out.loc[-30, ["xg_all", "xg_even"]], [.11+.11*(3-.11), .11])
    assert q.fixture_date.nunique() == 1
    quality[3] *= 20
    credit[3] *= 20
    pd.testing.assert_frame_equal(out, team_features(games, credit, quality, q))
