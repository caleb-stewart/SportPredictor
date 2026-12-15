from __future__ import annotations

import datetime as dt

from services.feature_builder import _latest_rolling_average_stmt


def test_latest_rolling_average_stmt_uses_strict_less_than_for_game_date():
    stmt = _latest_rolling_average_stmt(team_db_id=1, k_value=5, game_date=dt.date(2026, 2, 15))
    sql = str(stmt)

    assert "chl_games.game_date <" in sql


def test_nhl_pregame_features_include_the_most_recent_verified_result():
    from types import SimpleNamespace

    from db.models import ChlGame
    from services.feature_builder import _nhl_team_windows

    def game(home_id, home_goals, away_goals):
        return SimpleNamespace(
            home_team_id=home_id, home_goal_count=home_goals, away_goal_count=away_goals,
            home_shots_on_goal_total=35, away_shots_on_goal_total=27,
            home_power_play_percentage=0.25, away_power_play_percentage=0.0,
            home_faceoff_win_percentage=0.54, away_faceoff_win_percentage=0.46,
        )

    # The final most recent to the target matchup was played on the road.
    rows = [game(16, 2, 5), game(13, 1, 3)]
    db = SimpleNamespace(scalars=lambda _stmt: SimpleNamespace(all=lambda: rows))

    metrics = _nhl_team_windows(db, ChlGame, 4, 13, dt.date(2026, 12, 15), [1, 2])
    assert metrics["1"]["goals_for_avg"] == 5
    assert metrics["1"]["shots_for_avg"] == 27
    assert metrics["2"]["goals_for_avg"] == 3
    assert metrics["2"]["goals_against_avg"] == 2.5
