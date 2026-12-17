import datetime as dt
import hashlib
import json
from types import SimpleNamespace

import joblib
import pandas as pd
import pytest

from scripts import player_trial
from scripts.player_trial import confirmed, earlier_boxes, evaluate, issue


def sample(now):
    scheduled = (now + dt.timedelta(minutes=5)).isoformat()
    trial = {
        "league": "nhl",
        "game_id": 123,
        "home_team_id": 1,
        "away_team_id": 2,
        "issued": now.isoformat(),
        "roster_observed": now.isoformat(),
        "scheduled": scheduled,
        "game_date": str(now.date()),
        "teams": {"home": {"starter": 30}, "away": {"starter": 60}},
        "source": "test",
        "input_hash": "test",
        "home_probability": {"original": 0.51},
    }
    roster = {}
    for s, start in [("home", 30), ("away", 60)]:
        roster[s] = [{"player": start, "starter": True, "position": "G", "scratch": False}] + [
            {"player": start - i, "starter": False, "position": "C", "scratch": False} for i in range(1, 19)
        ]
    return trial, {**trial, "observed": now.isoformat(), "roster": roster}


def test_confirmation_cannot_use_a_later_or_unannounced_starter():
    now = dt.datetime(2026, 12, 16, 12, tzinfo=dt.UTC)
    trial, obs = sample(now)
    assert confirmed(obs, trial, now)
    assert not confirmed(obs, trial, now + dt.timedelta(minutes=5))
    assert not confirmed({**obs, "away_team_id": 9}, trial, now)
    assert not confirmed({**obs, "observed": (now + dt.timedelta(minutes=1)).isoformat()}, trial, now)
    obs["roster"]["home"][0]["starter"] = False
    assert not confirmed(obs, trial, now)


def test_backfill_observed_later_cannot_change_past_forecast(tmp_path):
    folder = tmp_path / "history/whl"
    folder.mkdir(parents=True)
    now = dt.datetime(2026, 12, 16, 12, tzinfo=dt.UTC)
    (folder / "1.json").write_text(json.dumps({"game_id": 1, "retrieved": now.isoformat(), "league": "whl"}))
    assert not earlier_boxes(tmp_path, "whl", [1], now - dt.timedelta(seconds=1))[0]
    assert len(earlier_boxes(tmp_path, "whl", [1], now)[0]) == 1


def test_scheduled_game_issues_once_and_scores_after_provider_confirmation(tmp_path, monkeypatch):
    now = dt.datetime(2026, 12, 16, 12, tzinfo=dt.UTC)

    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(
        player_trial, "dt", SimpleNamespace(datetime=Clock, UTC=dt.UTC, timedelta=dt.timedelta)
    )
    trial, obs = sample(now)
    games = []
    boxes = tmp_path / "players/nhl"
    boxes.mkdir(parents=True)
    for i in range(1, 10):
        date = pd.Timestamp(2026, 12, i)
        games.append(
            {
                "game_id": i,
                "game_date": date,
                "home_team_id": 1,
                "away_team_id": 2,
                "home_shots_on_goal_total": 25,
                "away_shots_on_goal_total": 30,
                "year": 2026,
            }
        )
        box = {"game_id": i, "game_date": str(date.date()), "league": "nhl", "retrieved": now.isoformat()}
        for side, tid, start in [("home", 1, 30), ("away", 2, 60)]:
            box[side] = {
                "id": tid,
                "skaters": [{"id": start - j, "goals": 0, "assists": 1} for j in range(1, 19)],
                "goalies": [{"id": start, "starter": True, "shots": 25, "saves": 21}],
            }
        (boxes / f"{i}.json").write_text(json.dumps(box))
    model = tmp_path / "private.joblib"
    joblib.dump({"games": pd.DataFrame(games), "goalies": {}}, model)
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    trial["model_sha256"] = sha
    (tmp_path / "comparisons").mkdir()
    (tmp_path / "comparisons/nhl-123.json").write_text(json.dumps(trial))
    row = {
        "league_id": 4,
        "game_id": 123,
        "game_date": trial["game_date"],
        "scheduled_time_utc": trial["scheduled"],
        "home_team_id": 1,
        "away_team_id": 2,
        "provider_final": False,
        "provider_pending_final": False,
        "home_goal_count": None,
        "away_goal_count": None,
    }

    def save():
        issue(tmp_path, tmp_path, "nhl", [obs], pd.DataFrame(), [row], sha)

    save()
    path = tmp_path / "player-trial/nhl-123.json"
    saved = path.read_bytes()
    probs = json.loads(saved)["probabilities"]
    assert probs["calibrated_goalie"] == pytest.approx(0.51)
    assert probs["roster"] == pytest.approx(0.51)
    obs["roster"]["away"][1]["player"] = 965
    save()
    assert saved == path.read_bytes()
    assert evaluate(tmp_path, "nhl", [row])["pending"] == 1
    row.update(provider_final=True, home_goal_count=3, away_goal_count=2)
    status = evaluate(tmp_path, "nhl", [row])
    assert status["goalie"]["scores"]["calibrated_goalie"]["correct"] == 1
    assert evaluate(tmp_path, "nhl", [{**row, "home_team_id": 3}])["excluded"] == 1
