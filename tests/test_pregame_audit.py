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
