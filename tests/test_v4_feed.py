import datetime as dt

import pytest

from scripts.v4_feed import nhl_lineup, whl_lineup

ROW = {
    "game_id": 2026020545,
    "game_date": "2026-12-15",
    "home_team_id": 68,
    "away_team_id": 2,
    "scheduled_time_utc": dt.datetime(2026, 12, 16, 2, tzinfo=dt.UTC),
}


def test_nhl_requires_explicit_pre_game_start_markers():
    game = {
        "id": ROW["game_id"],
        "gameDate": ROW["game_date"],
        "startTimeUTC": "2026-12-16T02:00:00Z",
        "gameState": "PRE",
        "gameScheduleState": "OK",
        "awayTeam": {"id": 2},
        "homeTeam": {"id": 68},
        "rosterSpots": [{"teamId": team, "sweaterNumber": 30, "playerId": team + 100} for team in (2, 68)],
    }
    header = "Game 0545 Start&nbsp;:&nbsp;MST Starting Lineup in Bold"
    player = '<td>Name</td><tr><td class="bold">30</td><td>G</td></tr></table>'
    html = header + player + player.replace("bold", "") + player + player
    roster = nhl_lineup(ROW, game, html)
    assert roster["away"][0]["player"] == 102 and roster["away"][0]["starter"]
    assert not roster["home"][0]["starter"]
    assert roster["home"][1]["scratch"] and not roster["home"][1]["starter"]
    with pytest.raises(ValueError):
        nhl_lineup(ROW, game, html.replace(":&nbsp;MST", "7:04 MST"))
    with pytest.raises(ValueError):
        nhl_lineup(ROW, {**game, "gameState": "LIVE"}, html)


def test_whl_export_minimizes_fields_and_refuses_live_results():
    summary = {
        "meta": {
            "id": ROW["game_id"],
            "home_team": "68",
            "visiting_team": "2",
            "date_played": ROW["game_date"],
            "started": "0",
            "pending_final": "0",
            "final": "0",
        },
        "home_team_lineup": {"goalies": [{"player_id": "4", "start": "1", "position_str": "G", "saves": 0}]},
        "visitor_team_lineup": [],
    }
    assert whl_lineup(ROW, summary) == {
        "home": [{"player": 4, "position": "G", "starter": True, "scratch": False}],
        "away": [],
    }
    summary["meta"]["started"] = "1"
    with pytest.raises(ValueError):
        whl_lineup(ROW, summary)


def test_player_updates_skip_saved_and_pending_then_back_off(monkeypatch):
    import httpx

    from scripts.v4_feed import recent_players

    calls = []

    def request(client, game):
        calls.append(game["game_id"])
        return httpx.Response(
            429, request=httpx.Request("GET", "https://example.org"), headers={"retry-after": "7200"}
        ).raise_for_status()

    monkeypatch.setattr("scripts.v4_feed.request_game", request)
    monkeypatch.setattr("scripts.v4_feed.time.time", lambda: 1000)
    rows = [
        {
            **ROW,
            "league_id": 4,
            "game_id": n,
            "provider_final": True,
            "provider_pending_final": n == 4,
            "home_goal_count": 2,
            "away_goal_count": 1,
        }
        for n in range(5)
    ]
    cooldowns = {}
    errors = []
    for _ in range(2):
        assert recent_players(rows, {3}, cooldowns, None, errors) == []
    assert calls == [2]
    assert errors == [["nhl", 2, 429]]
    assert cooldowns["nhl"] == 8200
