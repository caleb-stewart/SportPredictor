import datetime as dt
import gzip
import json

import httpx
import numpy as np
import pandas as pd
import pytest

from scripts.archive_hockey_v4 import Archive, retry_delay, season
from scripts.compare_hockey_history import clean_games, rating_rows
from scripts.hockey_history_data import COLUMNS
from scripts.shadow_hockey_v4 import evaluate, first_write, upcoming
from services.hockey_v4 import BASE, features, goalie_history


def finals():
    return clean_games(
        pd.DataFrame(
            [
                [4, i, date, 20252026, 1, 2, 3, 1, 32, 20, 0.125, 0.25, 0.6, 0.4]
                for i, date in enumerate(pd.date_range("2025-10-01", periods=17))
            ],
            columns=COLUMNS,
        )
    )


def test_resumes_partial_season_and_fails_closed_on_corruption(tmp_path, monkeypatch):
    offsets = []

    def answer(request):
        start = int(request.url.params["start"])
        offsets.append(start)
        if offsets == [0, 1]:
            return httpx.Response(403)
        item = {
            "gameId": 2025020001,
            "gameDate": "2025-10-02",
            "gamesStarted": 1,
            "playerId": start + 1,
            "homeRoad": "H" if start else "R",
            "shotsAgainst": 28,
            "saves": 27,
            "goalsAgainst": 1,
        }
        return httpx.Response(200, json={"data": [item], "total": 2})

    monkeypatch.setattr("scripts.archive_hockey_v4.time.sleep", lambda t: None)
    with httpx.Client(transport=httpx.MockTransport(answer)) as c:

        def collect():
            return season(Archive(tmp_path), c, 2025, dt.date(2026, 1, 1))

        with pytest.raises(httpx.HTTPStatusError):
            collect()
        assert len(collect()) == 2
        assert len(collect()) == 2 and offsets == [0, 1, 1]
        next(tmp_path.glob("*.gz")).write_bytes(gzip.compress(b"corrupt"))
        with pytest.raises(ValueError, match="Corrupt"):
            collect()


def test_persistent_cooldown_survives_new_process(tmp_path):
    requests = []

    def limit(request):
        requests.append(request)
        return httpx.Response(429, headers={"Retry-After": "600"})

    with httpx.Client(transport=httpx.MockTransport(limit)) as client:
        for _ in range(2):
            with pytest.raises(RuntimeError, match="cooldown"):
                Archive(tmp_path).fetch(client, "https://example.org", None, json.loads)
    assert len(requests) == 1
    assert retry_delay("Thu, 01 Jan 2099 00:00:00 GMT", 0) > 90


def test_backoff_slows_down_then_recovers(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr("scripts.archive_hockey_v4.time.sleep", sleeps.append)
    responses = iter([httpx.Response(503), httpx.Response(200, json={"ok": True})])
    with httpx.Client(transport=httpx.MockTransport(lambda req: next(responses))) as c:
        a = Archive(tmp_path)
        assert a.fetch(c, "https://example.org", None, json.loads)["ok"]
        assert a.interval == 2 and sleeps[0] > 3


def test_same_game_goalies_xg_and_final_do_not_change_its_pick():
    games = finals()
    before = features(games, "nhl")
    np.testing.assert_array_equal(before[BASE], rating_rows(games))
    games.loc[15, "home_win"] = 0
    games.loc[15, "home_goal_count"] = 0
    goalies = {15: [{"playerId": 42, "shotsAgainst": 30, "saves": 30, "homeRoad": "H", "gamesStarted": 1}]}
    after = features(games, "nhl", {15: np.array([3, 2])}, goalies)
    pd.testing.assert_frame_equal(before.iloc[:16], after.iloc[:16])
    assert after.iloc[16].projected_save > 0 and after.iloc[16].xg_even > 0
    future = games.iloc[16:][["game_id", "game_date", "home_team_id", "away_team_id", "year"]]
    offline = features(games.iloc[:16], "nhl", {15: np.array([3, 2])}, goalies, future)
    pd.testing.assert_frame_equal(offline, after)


def test_inconsistent_goalie_data_quarantined(tmp_path):
    rows = [
        {
            "gameId": 0,
            "gameDate": "2025-10-01",
            "gamesStarted": 1,
            "playerId": i,
            "homeRoad": side,
            "shotsAgainst": 20,
            "saves": 19,
            "goalsAgainst": 1,
        }
        for i, side in enumerate(("H", "R"))
    ]
    path = tmp_path / "goalies-2025.json.gz"
    path.write_bytes(gzip.compress(json.dumps(rows).encode()))
    assert len(goalie_history(tmp_path, finals())) == 1
    rows[0]["goalsAgainst"] = 2
    path.write_bytes(gzip.compress(json.dumps(rows).encode()))
    assert not goalie_history(tmp_path, finals())


def test_shadow_never_replaces_or_scores_in_progress(tmp_path):
    now = dt.datetime(2026, 12, 16, tzinfo=dt.UTC)
    game = {
        "game_id": 11,
        "league_id": 4,
        "scheduled_time_utc": (now + dt.timedelta(hours=1)).isoformat(),
        "game_date": "2026-12-15",
        "home_team_id": 2,
        "away_team_id": 1,
        "provider_pending_final": False,
        "provider_final": False,
        "home_goal_count": None,
        "away_goal_count": None,
    }
    cutoff = dt.date(2026, 12, 14)
    assert len(upcoming([game], "nhl", now, cutoff)) == 1
    assert upcoming([game], "nhl", now + dt.timedelta(hours=1), cutoff).empty
    path = tmp_path / "nhl-11.json"
    assert first_write(
        path,
        {
            **game,
            "issued": now.isoformat(),
            "challenger": "form",
            "home_probability": {"baseline": 0.5, "form": 0.56},
        },
    )
    assert not first_write(path, {"replacement": 1})
    game.update(home_goal_count=2, away_goal_count=1)
    assert upcoming([game], "nhl", now, cutoff).empty
    assert evaluate([game], tmp_path, "nhl")["pending"] == 1
    game.update(provider_final=True, away_team_id=3)
    assert evaluate([game], tmp_path, "nhl")["excluded"] == 1


def test_bulk_record_validation_rejects_short_files():
    from scripts.archive_hockey_v4 import team_file

    header = b"gameId,home_or_away,situation,xGoalsFor,xGoalsAgainst\n"
    row = b"2025020001,HOME,all,1.2,2.3\n"
    assert team_file(header + row * 10) == header + row * 10
    for bad in [header, header + row * 9, header + row * 9 + b"2025020001,HOME", b"<html>oops"]:
        with pytest.raises(ValueError):
            team_file(bad)


def test_goalie_signal_ignores_other_games_on_the_same_date():
    games = finals().iloc[:2].copy()
    games.loc[1, "game_date"] = games.loc[0, "game_date"]
    games.loc[1, ["home_team_id", "away_team_id"]] = [3, 4]
    a = features(games, "nhl")
    b = features(
        games,
        "nhl",
        goalies={0: [{"playerId": 42, "shotsAgainst": 35, "saves": 33, "homeRoad": "H", "gamesStarted": 1}]},
    )
    pd.testing.assert_frame_equal(a, b)
