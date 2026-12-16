import datetime as dt
import json

import pytest

from scripts.v4_availability import compare
from services.lineup_impact import nhl_report, proposal, resolve

NOW = dt.datetime(2026, 12, 16, 1, 55, tzinfo=dt.UTC)
PICK = {
    "game_id": 31,
    "league": "nhl",
    "home_team_id": 1,
    "away_team_id": 2,
    "issued": "2026-12-16T01:00:00+00:00",
    "scheduled": "2026-12-16T02:00:00+00:00",
    "game_date": "2026-12-15",
    "source": "test",
    "model_sha256": "abc",
    "challenger": "blend",
    "home_probability": {"blend": 0.52},
}


def sample():
    history = []
    for i in range(7):
        game = {"game_id": i, "game_date": f"2026-12-0{i + 1}", "league": "nhl", "retrieved": PICK["issued"]}
        for tid, side in [(1, "home"), (2, "away")]:
            game[side] = {
                "id": tid,
                "label": side,
                "skaters": [{"id": 400 + tid, "name": "A. Test", "goals": 1, "assists": 0}],
                "goalies": [
                    {"id": tid * 100 + i % 2, "starter": True, "shots": 30, "saves": 25 if i % 2 else 29}
                ],
            }
        history.append(game)
    roster = {}
    for i, s in [(1, "home"), (2, "away")]:
        roster[s] = [{"player": i * 100, "position": "G", "starter": True, "scratch": False}] + [
            {"player": i * 100 + 10 + j, "position": "C", "starter": False, "scratch": False}
            for j in range(18)
        ]
    roster["away"][1]["player"] = 402
    return history, [{**PICK, "roster": roster, "observed": NOW.isoformat()}]


def test_first_pick_and_no_post_start_or_future_data():
    history, obs = sample()
    trial = proposal(PICK, obs, history, None, NOW)
    assert trial["home_probability"]["availability"] < 0.52
    assert trial["home_probability"]["goalie"] == pytest.approx(0.52)
    assert not proposal(PICK, obs, history, None, NOW + dt.timedelta(minutes=5))
    assert trial == proposal(PICK, obs, history + [{**history[0], "game_date": PICK["game_date"]}], None, NOW)
    obs[0]["roster"]["away"][0]["starter"] = False
    assert not proposal(PICK, obs, history, None, NOW)


def test_report_never_overrides_dressed_player_or_double_counts():
    history, obs = sample()
    data = nhl_report(
        """"datePublished":"2026-12-15T14:00:00Z"<p>Away projected lineup</p><p>Injured: Alex Test (upper body)</p>""",
        NOW,
    )
    trial = proposal(PICK, obs, history, data, NOW)
    assert trial["teams"]["away"]["injury_returned_or_dressed"] == [402]
    assert not trial["teams"]["away"]["injury_matches"]
    assert trial["teams"]["away"]["missing_scoring"] == 0


def test_scratches_only_match_unique_team_jerseys():
    def row(pid):
        return {"roster": {"home": [{"player": pid, "jersey": 3, "scratch": not pid}], "away": []}}

    assert resolve([row(5), row(None)])["home"][0]["player"] == 5
    assert resolve([row(5), row(7), row(None)])["home"][0]["player"] is None


def test_settlement_matches_same_games(tmp_path):
    history, obs = sample()
    trial = proposal(PICK, obs, history, None, NOW)
    (tmp_path / "comparisons").mkdir()
    (tmp_path / "comparisons" / "nhl-31.json").write_text(json.dumps(trial))
    game = {
        **PICK,
        "league_id": 4,
        "scheduled_time_utc": PICK["scheduled"],
        "provider_final": True,
        "provider_pending_final": False,
        "home_goal_count": 2,
        "away_goal_count": 4,
    }
    report = compare(tmp_path, [game], "nhl")
    assert report["settled"] == 1
    assert report["comparisons"]["combined"]["correct"] == 1
    assert report["comparisons"]["combined"]["original_correct"] == 0


def test_final_boxscores_audit_changes_without_dropping_games(tmp_path):
    history, obs = sample()
    trial = proposal(PICK, obs, history, None, NOW)
    (tmp_path / "comparisons").mkdir()
    (tmp_path / "comparisons/nhl-31.json").write_text(json.dumps(trial))
    game = {
        **PICK,
        "league_id": 4,
        "scheduled_time_utc": PICK["scheduled"],
        "provider_final": True,
        "provider_pending_final": True,
        "home_goal_count": 2,
        "away_goal_count": 4,
    }
    assert compare(tmp_path, [game], "nhl")["pending"] == 1
    game["provider_pending_final"] = False
    assert compare(tmp_path, [game], "nhl")["starter_checks"]["unknown"] == 2
    (tmp_path / "players/nhl").mkdir(parents=True)
    actual = {**history[0], "game_date": PICK["game_date"], "game_id": 31}
    actual["away"]["goalies"][0]["id"] = 999
    (tmp_path / "players/nhl/31.json").write_text(json.dumps(actual))
    report = compare(tmp_path, [game], "nhl")
    assert report["starter_checks"] == {"matched": 1, "changed": 1, "unknown": 0}
    assert report["settled"] == 1
    assert compare(tmp_path, [{**game, "away_team_id": 99}], "nhl")["excluded"] == 1


def test_weekly_report_ignores_returns_and_expires(tmp_path):
    from scripts.v4_availability import WHL_TEAMS, current_report, weekly_report

    text = "WHL Weekly Report\nDecember 8, 2026\nBrandon   Injury  #1 Alex Test, F\n                  Return  #2 Brian Test, F\n"
    text += "\n".join(name + "   Nothing to Report" for name in list(WHL_TEAMS)[1:])
    report = weekly_report(text, "https://media.chl.ca/file.pdf", NOW)
    assert report["teams"]["201"] == ["a test"]
    folder = tmp_path / "injuries/whl"
    folder.mkdir(parents=True)
    (folder / "initial.json").write_text(json.dumps(report))
    day = dt.date.fromisoformat(PICK["game_date"])
    assert current_report(tmp_path, "whl", day, NOW) == report
    assert current_report(tmp_path, "whl", day, NOW - dt.timedelta(seconds=1)) is None
    assert current_report(tmp_path, "whl", day + dt.timedelta(days=1), NOW) is None


def test_no_fallback_to_stale_or_retracted_starters():
    history, obs = sample()
    earlier = {**obs[0], "observed": (NOW - dt.timedelta(minutes=11)).isoformat()}
    assert proposal(PICK, [earlier], history, None, NOW) is None
    updated = sample()[1][0]
    updated["roster"]["home"][0]["starter"] = False
    assert proposal(PICK, [{**obs[0], "observed": PICK["issued"]}, updated], history, None, NOW) is None
    obs[0]["roster"]["home"][0]["player"] = 999
    trial = proposal(PICK, obs, history, None, NOW)
    assert set(trial["home_probability"]) == {"original", "availability"}


def test_review_only_counts_matched_final_pregame_pairs(tmp_path):
    original = tmp_path / "shadow"
    original.mkdir()
    (tmp_path / "comparisons").mkdir()
    history, obs = sample()
    trial = proposal(PICK, obs, history, None, NOW)
    path = tmp_path / "comparisons/nhl-31.json"
    path.write_text(json.dumps(trial))
    game = {
        **PICK,
        "league_id": 4,
        "scheduled_time_utc": PICK["scheduled"],
        "provider_final": True,
        "provider_pending_final": False,
        "home_goal_count": 3,
        "away_goal_count": 2,
    }

    def eligible(row, sha="abc"):
        records = {}
        compare(tmp_path, [row], "nhl", eligible=records, dest=original, model_sha=sha)
        return records

    assert not eligible(game)
    (original / path.name).write_text(json.dumps(PICK))
    assert list(eligible(game)) == [31]
    assert not eligible(game, "different")
    assert not eligible({**game, "provider_pending_final": True})
    assert not eligible({**game, "scheduled_time_utc": NOW.isoformat()})
    assert not eligible({**game, "league_id": 1})
    assert not eligible({**game, "home_goal_count": 2})
    assert not eligible({**game, "home_team_id": 10})
    (path.parent / "nhl-copy.json").write_text(path.read_text())
    assert list(eligible(game)) == [31]
    trial["home_probability"].pop("goalie")
    path.write_text(json.dumps(trial))
    assert not eligible(game)
    trial["home_probability"].pop("combined")
    path.write_text(json.dumps(trial))
    assert not eligible(game)
