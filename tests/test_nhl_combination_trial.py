import datetime as dt

import pytest

from scripts.nhl_combination_trial import BEGIN, DIGEST, ELO, PENALTY, REGULATION, create, grade
from scripts.nhl_consensus import MODEL, SPEC, VERSION, save
from services.nhl_combination import NAMES, estimate, pooled


def test_live_paths_are_valid_before_puck_drop():
    probabilities = dict.fromkeys(NAMES, .55)
    spec = dict(weights=[1/len(NAMES)]*len(NAMES), timing=[.05]+[0.]*19)
    history = {1: [(BEGIN-dt.timedelta(hours=21), 1, True)], 2: [(BEGIN-dt.timedelta(hours=40), 2, False)]}
    p, route = estimate(probabilities, spec, 1, 2, BEGIN, history)
    assert p > .55 and route == "unanimous"
    probabilities["joint"] = .20
    combined, route = estimate(probabilities, spec, 1, 2, BEGIN, history)
    assert route == "split" and combined == pytest.approx(pooled(probabilities, spec))
    probabilities["joint"] = float("nan")
    with pytest.raises(ValueError):
        estimate(probabilities, spec, 1, 2, BEGIN, history)


def test_fallback_deadlines_provenance_and_scoring(tmp_path):
    issued = (BEGIN-dt.timedelta(hours=1)).isoformat()
    game = dict(game_id=12, game_date="2026-12-19", home_team_id=1, away_team_id=2,
                scheduled_time_utc=BEGIN.isoformat(), status="Scheduled", league_id=4, provider_final=False,
                provider_pending_final=False, home_goal_count=None, away_goal_count=None)
    record = dict(game, issued=issued, model=MODEL, spec=SPEC, features_through="2026-12-18",
                  probabilities=dict.fromkeys(NAMES[:5], .52))
    for folder in ("online-picks", "elo-trial", "nhl-period-trial", "nhl-penalty-trial"):
        (tmp_path/folder).mkdir()
    save(tmp_path/"online-picks/nhl-12.json", record)
    spec = dict(through="2026-12-14", history={}, weights=[1/9]*9, timing=[0.]*20)

    def observe(minutes):
        return create(tmp_path, game, spec, [game], BEGIN-dt.timedelta(minutes=minutes))

    assert observe(25) is None
    assert observe(15)["route"].startswith("fallback")
    assert observe(9) is None
    save(tmp_path/"elo-trial/nhl-12.json", dict(record, scheduled=BEGIN.isoformat(), league="nhl",
         model_sha256=MODEL, spec=ELO, probabilities={"v4": .52, "linked__svm": .42, "k10_r50__svm": .41}))
    shared = dict(record, baseline=.52, base_version=VERSION, base_issued=issued)
    save(tmp_path/"nhl-period-trial/pick-12.json", dict(shared, digest=REGULATION, single=.44))
    penalty = dict(shared, digest=PENALTY, penalty=.43)
    path = tmp_path/"nhl-penalty-trial/pick-12.json"
    save(path, dict(penalty, home_team_id=3))
    assert observe(30) is None
    save(path, dict(penalty, issued=(BEGIN-dt.timedelta(minutes=21)).isoformat()), True)
    assert observe(30) is None
    save(path, penalty, True)
    pick = observe(30)
    assert pick["route"] == "split" and pick["digest"] == DIGEST
    assert pick["pooled"] == pick["full"] < .5
    save(tmp_path/"pick-12.json", pick)
    game.update(provider_final=True, verified_stats=True, home_goal_count=1, away_goal_count=3)
    assert observe(20) is None
    result = grade(tmp_path, [game, dict(game, game_id=99)])
    assert result["missing"] == [99] and result["accuracy"]["full"] == .5
    assert result["changed"]["full"] == 1 and result["accuracy"]["baseline"] == 0
