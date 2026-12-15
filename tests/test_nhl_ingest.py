from __future__ import annotations

from datetime import date

import pytest

from services.nhl_client import NhlClient, NhlClientError, nhl_report_url
from services.nhl_ingest import (
    NhlIngestError,
    normalize_nhl_completed_game,
    normalize_nhl_schedule_game,
    parse_nhl_report_metrics,
)


def _team(team_id: int, place: str, common: str, abbrev: str) -> dict[str, object]:
    return {
        "id": team_id,
        "placeName": {"default": place},
        "commonName": {"default": common},
        "abbrev": abbrev,
        "logo": f"https://assets.nhle.com/logos/{abbrev}.svg",
    }


def test_report_url_uses_nhl_season_directory_and_game_suffix():
    assert nhl_report_url(2023020204, "GS", base_url="https://reports.example") == (
        "https://reports.example/20232024/GS020204.HTM"
    )
    assert nhl_report_url("2023020204", "fs", base_url="https://reports.example") == (
        "https://reports.example/20232024/FS020204.HTM"
    )


def test_schedule_client_extracts_game_week_payload_without_provider_specific_ids():
    client = NhlClient(requests_per_second=100)
    client._request_json = lambda path: {  # type: ignore[method-assign]
        "gameWeek": [
            {
                "date": "2023-11-10",
                "games": [
                    {
                        "id": 2023020204,
                        "gameDate": "2023-11-10",
                        "homeTeam": {"id": 7},
                        "awayTeam": {"id": 30},
                    }
                ],
            }
        ]
    }
    games = client.get_schedule_for_date(date(2023, 11, 10))
    assert [game["id"] for game in games] == [2023020204]


def test_schedule_client_does_not_accept_undated_fallback_games():
    client = NhlClient(requests_per_second=100)
    responses = iter(
        [
            {"gameWeek": []},
            {"games": [{"id": 2024020003, "homeTeam": {"id": 1}, "awayTeam": {"id": 2}}]},
        ]
    )
    client._request_json = lambda path: next(responses)  # type: ignore[method-assign]
    with pytest.raises(NhlClientError, match="did not identify"):
        client.get_schedule_for_date(date(2023, 11, 10))


def test_report_metrics_preserve_existing_power_play_and_faceoff_shapes():
    metrics = parse_nhl_report_metrics(
        "<td>Power Plays (Goals-Opp./PPTime)</td><td>2-5/06:41</td>"
        "<td>Power Plays (Goals-Opp./PPTime)</td><td>0-4/06:08</td>",
        "Per EV PP SH TOT <td>TOT</td><td>24-56/43%</td> Zone "
        "TOT 24-56/43% Per EV PP SH TOT <td>TOT</td><td>32-56/57%</td> Zone TOT 32-56/57%",
    )
    assert metrics["power_play"] == {
        "total": {"home": 4, "visiting": 5},
        "goals": {"home": 0, "visiting": 2},
    }
    assert metrics["fow"] == {"home": 32, "visiting": 24}
    assert metrics["complete"] is True


def test_schedule_normalizer_maps_nhl_ids_to_provider_compatible_schema():
    game = {
        "id": 2023020204,
        "season": 20232024,
        "gameType": 2,
        "gameDate": "2023-11-10",
        "startTimeUTC": "2023-11-11T00:00:00Z",
        "gameScheduleState": "OK",
        "homeTeam": _team(7, "Buffalo", "Sabres", "BUF"),
        "awayTeam": _team(30, "Minnesota", "Wild", "MIN"),
    }
    normalized = normalize_nhl_schedule_game(game)
    assert normalized["values"]["game_id"] == 2023020204
    assert normalized["values"]["home_team_id"] == 7
    assert normalized["values"]["away_team_id"] == 30
    assert normalized["home_team"]["hockeytech_id"] == 7
    assert normalized["away_team"]["name"] == "Minnesota Wild"


def test_completed_normalizer_populates_all_model_features():
    landing = {
        "id": 2023020204,
        "season": 20232024,
        "gameType": 2,
        "gameDate": "2023-11-10",
        "startTimeUTC": "2023-11-11T00:00:00Z",
        "gameState": "OFF",
        "venue": {"default": "KeyBank Center"},
        "periodDescriptor": {"number": 3},
        "homeTeam": {**_team(7, "Buffalo", "Sabres", "BUF"), "score": 3, "sog": 25},
        "awayTeam": {**_team(30, "Minnesota", "Wild", "MIN"), "score": 2, "sog": 35},
        "summary": {
            "scoring": [
                {"periodDescriptor": {"number": 1}, "goals": [{"teamAbbrev": "MIN"}, {"teamAbbrev": "BUF"}]},
                {"periodDescriptor": {"number": 2}, "goals": [{"teamAbbrev": "BUF"}]},
            ]
        },
    }
    normalized = normalize_nhl_completed_game(
        landing,
        game_summary_html=(
            "Power Plays (Goals-Opp./PPTime) 2-5/06:41 "
            "Power Plays (Goals-Opp./PPTime) 0-4/06:08"
        ),
        faceoff_summary_html=(
            "Per EV PP SH TOT 1 6-14/43% TOT 21-50/42% 1-1/100% 2-5/40% 24-56/43% Zone "
            "TOT 24-56/43% Per EV PP SH TOT 1 8-14/57% TOT 29-50/58% 3-5/60% 0-1/0% 32-56/57% Zone"
        ),
    )
    values = normalized["values"]
    assert normalized["stats_complete"] is True
    assert values["home_goal_count"] == 3
    assert values["away_goal_count"] == 2
    assert values["home_shots_on_goal_total"] == 25
    assert values["away_shots_on_goal_total"] == 35
    assert values["home_power_play_percentage"] == 0.0
    assert values["away_power_play_percentage"] == 0.4
    assert values["home_faceoff_win_percentage"] == 32 / 56
    assert values["away_faceoff_win_percentage"] == 24 / 56
    assert values["scoring_breakdown"] == {"home": {"1": 1, "2": 1}, "visiting": {"1": 1}}


def test_structured_nhl_stats_validate_both_teams_and_preserve_missing_fields():
    game = {
        "id": 2026020527, "gameDate": "2026-12-13", "gameState": "OFF",
        "homeTeam": {**_team(12, "Carolina", "Hurricanes", "CAR"), "score": 4},
        "awayTeam": {**_team(6, "Boston", "Bruins", "BOS"), "score": 1},
    }
    stats = [
        {"category": "powerPlay", "homeValue": "0/3", "awayValue": "0/2"},
        {"category": "faceoffWins", "homeValue": "32/56", "awayValue": "24/56"},
        {"category": "sog", "homeValue": 36, "awayValue": 16},
    ]
    result = normalize_nhl_completed_game(game, team_game_stats=stats)
    assert result["stats_complete"]
    assert result["values"]["provider_final"] is True
    assert result["values"]["fow"] == {"home": 32, "visiting": 24}
    assert result["values"]["home_power_play_percentage"] == 0
    assert result["values"]["home_shots_on_goal_total"] == 36

    stats[1]["homeValue"] = "24/56"
    partial = normalize_nhl_completed_game(game, team_game_stats=stats)
    assert not partial["stats_complete"]
    assert "fow" not in partial["update_values"]
    assert "home_faceoff_win_percentage" not in partial["update_values"]

    game["gameState"] = "LIVE"
    with pytest.raises(NhlIngestError, match="confirmed final score"):
        normalize_nhl_completed_game(game, team_game_stats=stats)
    game["gameState"] = "OFF"
    assert normalize_nhl_schedule_game(game)["values"]["provider_pending_final"] is True
