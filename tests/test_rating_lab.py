import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from scripts.rating_lab import choose, variants
from services.hockey_ratings import PAIR, TREND, alternative, gradient
from tests.test_offseason import schedule


def test_ordered_score_matches_numerical_gradient():
    bounds = [-np.inf, -1.4, -0.7, 0, 0.7, 1.4, np.inf]
    for i, m in enumerate([-5, -2, -1, 1, 2, 4]):

        def loglike(x, i=i):
            return np.log(expit(bounds[i + 1] - x) - expit(bounds[i] - x))

        assert gradient(0.6, m) == pytest.approx((loglike(0.600001) - loglike(0.599999)) / 2e-6)
    with pytest.raises(ValueError):
        gradient(0.1, 0)


def test_future_changes_and_venue_direction():
    games = schedule()
    result = alternative(games)
    changes = games.copy()
    changes.loc[3, "home_goal_count"] = 0
    changes.loc[3, "away_shots_on_goal_total"] = 50
    other = alternative(changes)
    pd.testing.assert_frame_equal(result.iloc[:4], other.iloc[:4])
    assert other.loc[4, "standard_margin"] < result.loc[4, "standard_margin"]
    switched = games.copy()
    switched.loc[3, ["home_team_id", "away_team_id"]] = [2, 1]
    reverse = alternative(switched)
    np.testing.assert_allclose(result.loc[3, PAIR], -reverse.loc[3, PAIR])
    np.testing.assert_array_equal(result.loc[8, TREND], 0)
    games.loc[1, "game_date"] = games.loc[0, "game_date"]
    with pytest.raises(ValueError, match="same-day"):
        alternative(games)


def test_screen_respects_all_gates_and_matched_features():
    for league in ["whl", "nhl"]:
        p = variants(league)
        assert p["trees"] == p["single"] == ["elo", *p["no_elo"]]
    base = {"correct": 20, "log_loss": 0.65, "brier": 0.23}
    table = {"v4": base, "bad": dict(base, correct=22, log_loss=0.64)}
    assert choose(table) == "v4"
    table["good"] = dict(base, correct=21, log_loss=0.64, brier=0.22)
    assert choose(table) == "good"
