import numpy as np
import pandas as pd
import pytest

from scripts.strength_replay import freeze
from scripts.strength_trial import price
from scripts.train_hockey_v4 import estimate
from services.schedule_strength import Ratings, adjusted


def games():
    return pd.DataFrame(
        {
            "game_id": range(5),
            "year": 2025,
            "game_date": pd.to_datetime(
                ["2025-10-01", "2025-10-01", "2025-10-03", "2025-10-03", "2025-10-04"]
            ),
            "home_team_id": [1, 3, 1, 2, 2],
            "away_team_id": [2, 4, 3, 4, 3],
            "home_goal_count": [3, 0, 4, 3, 2],
            "away_goal_count": [1, 2, 1, 4, 0],
            "home_shots_on_goal_total": 31,
            "away_shots_on_goal_total": 25,
            "home_win": [1, 0, 1, 0, 1],
        }
    )


def test_opponent_changes_prior_opponent_rating_only_when_linked():
    results = []
    for local in [False, True]:
        state = Ratings(3)
        state.update(np.array([0]), np.array([1]), np.ones((1, 3)), local=local)
        before = state.mean[0].copy()
        state.update(np.array([1]), np.array([2]), np.ones((1, 3)), local=local)
        results.append(state.mean[0] - before)
        assert np.linalg.eigvalsh(state.covariance).min() > 0
        last = state.mean.copy()
        state.offseason()
        np.testing.assert_allclose(state.mean, last / 2)
    assert (results[0] > 0).all()
    np.testing.assert_array_equal(results[1], 0)


def test_future_results_do_not_affect_fixture_and_same_day_order():
    frame = games()
    expected = adjusted(frame)
    changed = frame.copy()
    changed.loc[2, "home_goal_count"] = 0
    changed.loc[2, "home_win"] = 0
    pd.testing.assert_frame_equal(expected.iloc[:4], adjusted(changed).iloc[:4])
    pd.testing.assert_frame_equal(expected, adjusted(frame.iloc[[1, 0, 3, 2, 4]]).sort_index())
    fresh = adjusted(frame.iloc[:2], changed.iloc[2:4])
    pd.testing.assert_frame_equal(expected.iloc[:4], fresh)
    with pytest.raises(ValueError, match="follow"):
        adjusted(frame, frame.iloc[:1])
    frame.loc[1, "home_team_id"] = 1
    with pytest.raises(ValueError, match="Ambiguous"):
        adjusted(frame)


def test_linear_spec_reproduces_logistic_fit():
    frame = games()
    cols = ["home_goal_count", "away_goal_count"]
    spec = freeze(frame, {"team": cols})
    result = [price(r, spec)["team"] for r in frame.to_dict("records")]
    expected = estimate("team").fit(frame[cols], frame.home_win).predict_proba(frame[cols])[:, 1]
    np.testing.assert_allclose(result, expected, atol=1e-10)
    with pytest.raises(ValueError, match="Invalid"):
        price({"home_goal_count": np.nan, "away_goal_count": 1}, spec)
