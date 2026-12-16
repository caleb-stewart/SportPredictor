import pytest

from services.nhl_ingest import NhlIngestError
from services.nhl_seasons import _normalize_report_game, _report_index


def test_season_reports_join_by_team_and_preserve_the_official_shootout_final():
    game = {
        "id": 2025020001,
        "season": 20252026,
        "gameType": 2,
        "gameDate": "2025-10-07",
        "gameState": "OFF",
        "gameScheduleState": "OK",
        "homeTeam": {"id": 13, "score": 3},
        "awayTeam": {"id": 16, "score": 2},
    }
    home, away = (
        {"gameId": game["id"], "gameDate": game["gameDate"], "teamId": team, "homeRoad": side}
        for team, side in [(13, "H"), (16, "R")]
    )
    reports = {
        "summary": _report_index("summary", [
            {**away, "goalsFor": 2, "shotsForPerGame": 24.0},
            {**home, "goalsFor": 2, "shotsForPerGame": 34.0},
        ]),
        "powerplay": _report_index("powerplay", [
            {**home, "powerPlayGoalsFor": 0, "ppOpportunities": 0},
            {**away, "powerPlayGoalsFor": 1, "ppOpportunities": 3},
        ]),
        "faceoffwins": _report_index("faceoffwins", [
            {**away, "faceoffsWon": 24, "faceoffsLost": 32, "totalFaceoffs": 56},
            {**home, "faceoffsWon": 32, "faceoffsLost": 24, "totalFaceoffs": 56},
        ]),
    }

    values = _normalize_report_game(game, reports)["values"]
    assert (values["home_goal_count"], values["away_goal_count"]) == (3, 2)
    assert (values["home_shots_on_goal_total"], values["away_shots_on_goal_total"]) == (34, 24)
    assert values["fow"] == {"home": 32, "visiting": 24}
    assert values["home_power_play_percentage"] == 0.0
    assert values["scorebar_snapshot"]["_team_stats"] == {"source": "nhl_stats", "complete": True}
    assert "scoring_breakdown" not in values

    class Reports:
        def get_faceoff_summary_report(self, game_id):
            assert game_id == game["id"]
            return "Per EV PP SH TOT TOT 24-56/43% Zone Per EV PP SH TOT TOT 32-56/57% Zone"

    home_stats = reports["faceoffwins"][(game["id"], 13)]
    home_stats.update(faceoffsLost=25, totalFaceoffs=57)
    corrected = _normalize_report_game(game, reports, Reports())["values"]
    assert corrected["fow"] == values["fow"]
    assert corrected["scorebar_snapshot"]["_team_stats"]["source"] == "nhl_stats_with_faceoff_summary"
    home_stats.update(faceoffsWon=31, faceoffsLost=26)
    with pytest.raises(NhlIngestError, match="disagree on wins"):
        _normalize_report_game(game, reports, Reports())
    home_stats["faceoffsWon"] = 24
    with pytest.raises(NhlIngestError, match="faceoff wins and losses"):
        _normalize_report_game(game, reports)


def test_season_reports_reject_duplicate_team_games():
    row = {"gameId": 2025020001, "teamId": 13}
    with pytest.raises(NhlIngestError, match="repeated a game and team"):
        _report_index("summary", [row, row])
