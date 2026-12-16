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


def test_app_comparison_freezes_first_observed_version_and_only_scores_matched_finals(tmp_path):
    import datetime as dt
    import json

    from scripts.season_trial import SPEC, capture_app, evaluate

    now = dt.datetime(2026, 12, 16, 20, tzinfo=dt.UTC)
    start = now + dt.timedelta(hours=1)
    fixture = {
        "game_id": 1,
        "away_team_id": 10,
        "home_team_id": 20,
        "scheduled_time_utc": start.isoformat(),
        "game_date": "2026-12-16",
        "league_id": 1,
        "home_goal_count": 2,
        "away_goal_count": 3,
        "provider_final": True,
        "provider_pending_final": False,
    }
    app = {
        "game_id": 1,
        "away_team_id": 10,
        "home_team_id": 20,
        "scheduled": start.isoformat(),
        "probability": 0.5,
        "home_pick": False,
        "predicted": now.isoformat(),
        "model_version": "initial",
    }
    capture_app(tmp_path, [app], {1: fixture}, start)
    capture_app(tmp_path, [{**app, "home_team_id": 30}], {1: fixture}, now)
    assert not list((tmp_path / "app").glob("*.json"))
    capture_app(tmp_path, [app], {1: fixture}, now)
    capture_app(tmp_path, [{**app, "model_version": "later", "probability": 0.8}], {1: fixture}, now)
    assert json.loads((tmp_path / "app/whl-1.json").read_text())["model_version"] == "initial"
    pick = {
        **app,
        "game_date": fixture["game_date"],
        "v4": 0.7,
        "season": 0.4,
        "original_issued": now.isoformat(),
        "issued": now.isoformat(),
        "spec_sha256": SPEC["whl"],
    }
    (tmp_path / "picks").mkdir()
    (tmp_path / "picks/whl-1.json").write_text(json.dumps(pick))
    assert evaluate(tmp_path, [{**fixture, "provider_pending_final": True}], "whl", {})["pending"] == 1
    assert evaluate(tmp_path, [{**fixture, "away_team_id": 107}], "whl", {})["excluded"] == 1
    result = evaluate(
        tmp_path,
        [fixture],
        "whl",
        {1: {"home_win": 0, "home_probability": {"original": 0.7, "combined": 0.6}}},
    )
    assert result["vs_app"]["scores"]["app"]["correct"] == 1
    assert result["vs_app"]["scores"]["v4"]["lost"] == 1
    assert result["lineups_vs_app"]["scores"]["combined"]["lost"] == 1
    assert result["vs_v4"]["scores"]["season"]["gained"] == 1
    assert "weekly_intervals" not in result["vs_v4"]
    json.dumps(result, allow_nan=False)
