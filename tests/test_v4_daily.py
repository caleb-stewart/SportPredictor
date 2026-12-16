import datetime as dt
import json

import pytest

from scripts.shadow_hockey_v4 import first_write
from scripts.v4_daily import prior_results, run

CUTOFF = dt.date(2026, 12, 14)
NOW = dt.datetime(2026, 12, 16, 15, tzinfo=dt.UTC)
BASE = {
    "league_id": 4,
    "game_id": 3,
    "season_id": "20262027",
    "game_date": "2026-12-15",
    "home_team_id": 1,
    "away_team_id": 2,
    "scheduled_time_utc": "2026-12-16T01:00:00+00:00",
    "provider_pending_final": False,
    "provider_final": True,
    "home_goal_count": 2,
    "away_goal_count": 1,
    "home_shots_on_goal_total": 31,
    "away_shots_on_goal_total": 28,
    "verified_stats": True,
}


def feed(*games):
    return {
        "games": list(games),
        "cooldowns": {},
        "lineup_errors": [],
        "observations": [],
        "asof": NOW.isoformat(),
    }


def test_first_issuance_survives_pending_final_and_duplicate_run(tmp_path):
    dest = tmp_path / "shadow" / "20261214"
    dest.mkdir(parents=True)
    path = dest / "nhl-3.json"
    first_write(
        path,
        {
            **BASE,
            "issued": "2026-12-15T23:00:00+00:00",
            "challenger": "test",
            "home_probability": {"baseline": 0.43, "test": 0.69},
        },
    )
    original = path.read_bytes()
    a = run(tmp_path, CUTOFF, feed({**BASE, "provider_pending_final": True}), NOW)
    assert a["leagues"]["nhl"]["pending"] == 1
    b = run(tmp_path, CUTOFF, feed(BASE), NOW)
    assert b == run(tmp_path, CUTOFF, feed(BASE), NOW)
    score = b["leagues"]["nhl"]
    assert score["settled"] == score["additional_correct"] == score["challenger"]["selected_correct"] == 1
    assert score["challenger"]["auc"] is None
    assert path.read_bytes() == original
    assert json.loads((tmp_path / "daily/20261214/latest.json").read_text()) == b
    c = run(tmp_path, CUTOFF, feed({**BASE, "home_team_id": 4}), NOW)
    assert c["leagues"]["nhl"]["excluded"] == 1


def test_today_scores_and_unverified_shots_never_enter_features():
    rows = [
        BASE,
        {**BASE, "game_id": 8, "game_date": "2026-12-16"},
        {**BASE, "game_id": 9, "verified_stats": False},
    ]
    valid, missing = prior_results(rows, "nhl", CUTOFF, NOW.date())
    assert missing == [9] and valid.game_id.tolist() == [3]


def test_stale_input_or_late_lineup_refused(tmp_path):
    with pytest.raises(ValueError, match="Stale"):
        run(tmp_path, CUTOFF, feed(BASE), NOW + dt.timedelta(hours=1))
    data = feed(BASE)
    data["observations"] = [{"observed": NOW.isoformat(), "scheduled": BASE["scheduled_time_utc"]}]
    with pytest.raises(ValueError, match="lineup"):
        run(tmp_path, CUTOFF, data, NOW)


def test_rolling_forecast_uses_yesterday_and_skips_unresolved_teams(tmp_path, monkeypatch):
    captured = []
    monkeypatch.setattr(
        "scripts.v4_daily.record", lambda model, rows, dest, **kw: captured.append((rows, kw))
    )
    monkeypatch.setattr("scripts.v4_daily.update_optional", lambda *args: ({}, {4: [0.2, 0.4]}))
    waiting = {**BASE, "game_id": 7, "provider_final": False, "home_team_id": 3, "away_team_id": 4}
    today = {
        **BASE,
        "game_id": 8,
        "game_date": "2026-12-16",
        "scheduled_time_utc": "2026-12-17T01:00:00+00:00",
        "home_goal_count": None,
        "away_goal_count": None,
        "provider_final": False,
    }
    run(tmp_path, CUTOFF, feed(BASE, waiting, today, {**today, "game_id": 9, "home_team_id": 3}), NOW)
    rows, kw = captured[0]
    assert rows == [today]
    assert kw["history"].game_id.tolist() == [3]
    assert kw["feature_date"] == dt.date(2026, 12, 15)
