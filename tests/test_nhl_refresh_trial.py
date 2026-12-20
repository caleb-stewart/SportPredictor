import datetime as dt
import gzip
import json

import pytest

from scripts.nhl_consensus import MODEL, SPEC, save
from scripts.nhl_refresh_trial import BEGIN, COEFFICIENT, digest, grade, pending, record, snapshot, update
from scripts.player_trial import NHL_COEFFICIENT


def before(minutes):
    return BEGIN-dt.timedelta(minutes=minutes)


def test_refresh_accepts_only_matching_goalie_and_counts_missing(tmp_path):
    assert COEFFICIENT == NHL_COEFFICIENT
    row = dict(league_id=4, game_id=3, home_team_id=8, away_team_id=7, game_date="2026-12-20",
               scheduled_time_utc=BEGIN.isoformat(), provider_final=False, provider_pending_final=False,
               home_goal_count=None, away_goal_count=None, verified_stats=False)
    first = dict(row, issued=before(300).isoformat(), model=MODEL, spec=SPEC, snapshot="a",
                 features_through="2026-12-19", probabilities=dict(likelihood=.49, v4=.47))
    (tmp_path/"online-picks").mkdir()
    (tmp_path/"player-trial").mkdir()
    save(tmp_path/"online-picks/nhl-3.json", first)
    assert pending(tmp_path, row, before(22)) is None
    assert pending(tmp_path, row, before(17)) == (first, None)
    assert pending(tmp_path, row, before(9)) is None
    fallback = record(row, first, None, None, before(16), "d")
    assert fallback["joint"] == fallback["first"] == fallback["refresh"]
    delta = COEFFICIENT*.6
    source = dict(row, scheduled=BEGIN.isoformat(), version="player-1", model_sha256=MODEL, league="nhl",
                  roster_observed=before(37).isoformat(), issued=before(35).isoformat(), goalie_change=.6,
                  probabilities=dict(v4=.47, calibrated_goalie=update(.47, delta)))
    file = tmp_path/"player-trial/nhl-3.json"
    for changed in [dict(home_team_id=7), dict(issued=before(8).isoformat()), dict(goalie_change=-1),
                    dict(roster_observed=before(46).isoformat()), dict(model_sha256="other")]:
        save(file, dict(source, **changed), True)
        assert pending(tmp_path, row, before(27)) is None
    save(file, source, True)
    first, player = pending(tmp_path, row, before(28))
    assert player["shift"] == delta
    forecast = dict(through="2026-12-19", probability=.51)
    assert record(row, first, player, forecast, before(9), "d") is None
    pick = record(row, first, player, forecast, before(27), "d")
    assert pick["joint"] > pick["goalie"] > .5
    save(tmp_path/"pick-3.json", pick)
    with pytest.raises(FileExistsError):
        save(tmp_path/"pick-3.json", fallback)
    final = dict(row, verified_stats=True, provider_final=True, home_goal_count=3, away_goal_count=2)
    assert pending(tmp_path, final, before(28)) is None
    score = grade(tmp_path, [final, dict(final, game_id=5)])
    assert score["missing"] == [5] and score["paired"] == 1
    assert score["accuracy"] == dict(first=0., refresh=.5, goalie=.5, joint=.5)


def test_fresh_snapshot_is_required(tmp_path):
    raw = json.dumps([dict(league_id=4, game_id=1)]).encode()
    (tmp_path/"schedules").mkdir()
    path = tmp_path/"schedules"/(digest(raw)+".json.gz")
    path.write_bytes(gzip.compress(raw))
    save(tmp_path/"latest.json", dict(schedule=digest(raw), asof=before(31).isoformat()))
    assert snapshot(tmp_path, before(15))[1] == digest(raw)
    with pytest.raises(ValueError, match="Stale"):
        snapshot(tmp_path, BEGIN)
    path.write_bytes(gzip.compress(raw+b" "))
    with pytest.raises(ValueError, match="digest"):
        snapshot(tmp_path, before(15))
