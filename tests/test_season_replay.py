import pandas as pd
import pytest

from scripts.season_replay import select
from services.hockey_season import season_features


def game(day, year=2025):
    return {
        "game_id": day,
        "game_date": pd.Timestamp(year, 11, day),
        "year": year,
        "home_team_id": 1,
        "away_team_id": 2,
        "home_goal_count": 3,
        "away_goal_count": 2,
        "home_shots_on_goal_total": 30,
        "away_shots_on_goal_total": 25,
    }


def test_season_inputs_are_pregame_and_reset():
    games = pd.DataFrame([game(1), game(2), game(3, 2026)])
    original = season_features(games)
    assert original.loc[1].eq(0).all() and original.loc[3].eq(0).all()
    assert original.loc[2, "season_goals"] > 0 and original.loc[2, "away_trip"] == 1
    assert original.loc[2, "rematch"] == 1 and original.loc[2, "away_travel_b2b"] == 0
    games.loc[1, "away_goal_count"] = 7
    pd.testing.assert_frame_equal(original, season_features(games))
    fixture = games.iloc[1:2].drop(columns=["home_goal_count", "away_goal_count"])
    pd.testing.assert_frame_equal(original.iloc[:2], season_features(games.iloc[:1], fixture))
    with pytest.raises(ValueError):
        season_features(games, fixture)


def test_development_requires_accuracy_and_both_probability_metrics():
    scores = {
        "v4": {"accuracy": 0.60, "log_loss": 0.65, "brier": 0.22},
        "season": {"accuracy": 0.61, "log_loss": 0.64, "brier": 0.23},
        "schedule": {"accuracy": 0.59, "log_loss": 0.61, "brier": 0.20},
    }
    assert select(scores) is None
    scores["season"]["brier"] = 0.21
    assert select(scores) == "season"
