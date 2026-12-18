import datetime as dt
import gzip
import json

import pytest

from scripts.pregame_audit import archive, check, confirmed
from scripts.pregame_trial import SPEC
from scripts.v4_daily import preserve


def sample():
    pick = {
        "game_id": 8,
        "league": "nhl",
        "home_team_id": 1,
        "away_team_id": 2,
        "game_date": "2026-12-18",
        "features_through": "2026-12-17",
        "training_through": "2026-12-14",
        "model_sha256": "digest",
        "scheduled": "2026-12-19T01:00:00+00:00",
        "issued": "2026-12-18T20:00:00+00:00",
        "challenger": "baseline",
        "home_probability": {"baseline": 0.49},
        "snapshot": "schedule",
        "features": {},
    }
    trial = {
        **pick,
        "issued": "2026-12-18T20:00:01+00:00",
        "original_issued": pick["issued"],
        "spec": SPEC["nhl"],
        "schedule": "schedule",
        "extra": {"usable": False},
        "probabilities": {"v4": 0.49, "players": 0.49},
        "detail": {"tiers": {"v4": "even", "players": "even"}, "close": True},
    }
    spec = {"league": "nhl", "v4": "digest", "through": "2026-12-14", "models": {"players": {}}}
    return pick, trial, spec, {**pick, "scheduled_time_utc": pick["scheduled"]}


def test_receipt_reproduces_with_frozen_cutoff_and_rejects_edits():
    pick, t, s, g = sample()
    check(pick, t, s, g)
    for edits in (
        {"issued": pick["scheduled"]},
        {"probabilities": {"v4": 0.49, "players": 0.53}},
        {"features_through": "2026-12-18"},
        {"detail": {"tiers": {}, "close": False}},
    ):
        with pytest.raises(ValueError):
            check(pick, t | edits, s, g)


def test_archive_rejects_changed_report(tmp_path):
    key = preserve(tmp_path, {"count": 2})
    assert archive(tmp_path, key) == {"count": 2}
    (tmp_path / f"{key}.json.gz").write_bytes(gzip.compress(b"{}"))
    with pytest.raises(ValueError):
        archive(tmp_path, key)


def test_check_original_goalie_marker_and_time(tmp_path):
    pick, t, _, _ = sample()
    observed = dt.datetime.fromisoformat(pick["scheduled"]) - dt.timedelta(minutes=2)
    teams = {"home": {"starter": 9}, "away": {"starter": 11}}
    lineup = {
        **t,
        "teams": teams,
        "roster_observed": observed.isoformat(),
        "issued": (observed + dt.timedelta(seconds=5)).isoformat(),
        "home_probability": {"original": 0.49},
    }
    roster = {
        k: [{"player": v["starter"], "starter": True, "scratch": False, "position": "G"}]
        for k, v in teams.items()
    }
    path = tmp_path / observed.strftime("%Y%m%dT%H%M%S%fZ.json")
    path.write_text(json.dumps({**pick, "roster": roster, "observed": observed.isoformat()}))
    assert confirmed(lineup, pick, tmp_path) == 120
    teams["home"]["starter"] = 42
    with pytest.raises(ValueError, match="starter"):
        confirmed(lineup, pick, tmp_path)


def test_rebuild_uses_original_schedule_and_rejects_changed_box_history(tmp_path, monkeypatch):
    import joblib
    import pandas as pd

    from scripts import offseason_replay, player_trial
    from scripts.pregame_audit import rebuild_inputs

    daily = tmp_path / "daily/20261214"
    folder = daily / "pregame-trial"
    folder.mkdir(parents=True)
    _, trial, _, row = sample()
    row.update(
        league_id=4,
        provider_final=False,
        provider_pending_final=False,
        home_goal_count=None,
        away_goal_count=None,
    )
    key = preserve(daily / "schedules", [row])
    trial["detail"].update(current_schedule=key, box_digest="saved", boxes=0)
    trial["extra"] = {
        "usable": False,
        "production": 0.0,
        "depth": 0.0,
        "suppression": 0.0,
        "familiarity": 0.0,
        "rotation_saves": 0.0,
        "workload": 0.0,
    }
    path = folder / "nhl-8.json"
    path.write_text(json.dumps(trial))
    past = pd.DataFrame(
        [
            {
                "game_id": 7,
                "game_date": pd.Timestamp("2026-12-13"),
                "year": 2026,
                "home_team_id": 1,
                "away_team_id": 2,
            }
        ]
    )
    monkeypatch.setattr(offseason_replay, "verify", lambda root: {})
    monkeypatch.setattr(joblib, "load", lambda path: {"through": "2026-12-14", "games": past})

    def earlier(daily, league, ids, now):
        assert ids == {7} and league == "nhl" and now.isoformat() == trial["issued"]
        return {}, "saved"

    monkeypatch.setattr(player_trial, "earlier_boxes", earlier)
    assert rebuild_inputs(tmp_path) == {"nhl": 1, "whl": 0}
    trial["detail"]["box_digest"] = "changed"
    path.write_text(json.dumps(trial))
    with pytest.raises(ValueError, match="box set"):
        rebuild_inputs(tmp_path)
