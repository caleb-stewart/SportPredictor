import datetime as dt
import json

import pytest

from scripts import nhl_late_starters as late
from scripts.nhl_late_verify import reconstruct
from scripts.nhl_consensus import SPEC

GID = 2026020586
KEY = f"nhl-{GID}"
START = late.stamp("2026-12-22T00:00:00Z")
GAME = dict(game_id=GID,league_id=4,game_date="2026-12-21",home_team_id=1,away_team_id=2,status="Pre-game",
            provider_final=False,provider_pending_final=False,home_goal_count=None,away_goal_count=None,
            scheduled_time_utc=START.isoformat())


def before(seconds):
    return START-dt.timedelta(seconds=seconds)


def setup_inputs(daily):
    for f in ("lineups/"+KEY,"player-trial","comparisons",late.RULE.folder,"online-picks"):
        (daily/f).mkdir(parents=True)
    base = dict(GAME,model=late.MODEL,spec=SPEC,issued=before(3600).isoformat(),
                features_through="2026-12-20",probabilities=dict(likelihood=.54))
    late.save(daily/"online-picks"/(KEY+".json"),base)
    folder = daily/late.RULE.folder
    late.save(folder/"inputs-2026-12-21.json",dict(games={str(GID):GAME}))
    parent = dict(GAME,trial=late.RULE.name,weights=late.RULE.weights,route="split",opportunity=.51,
                  baseline=.54,issued=before(1200).isoformat(),base_issued=base["issued"])
    late.save(folder/f"pick-{GID}.json",parent)
    common = dict(GAME,scheduled=START.isoformat(),league="nhl",roster_observed=before(300).isoformat(),
                  input_hash="a"*64,model_sha256=late.MODEL)
    comp = dict(common,version="lineup-1",issued=before(290).isoformat(),home_probability=dict(original=.44),
                teams=dict(home=dict(team=1,starter=3),away=dict(team=2,starter=4)))
    late.save(daily/"comparisons"/(KEY+".json"),comp)
    obs = dict(common,observed=common["roster_observed"],roster={
        side:[dict(player=i,position="G",starter=True,scratch=False)] for side,i in [("home",3),("away",4)]})
    del obs["game_date"]
    late.save(daily/"lineups"/KEY/before(300).strftime("%Y%m%dT%H%M%S%fZ.json"),obs)
    player = dict(common,version="player-1",issued=before(280).isoformat(),goalie_change=-1,
                  probabilities=dict(v4=.44,roster=late.update(.44,.4),calibrated_goalie=late.update(.44,-late.COEFFICIENT)),
                  signals=dict(attack=1,suppression=0,net=.2))
    late.save(daily/"player-trial"/(KEY+".json"),player)


def test_verified_probabilities_and_immutable_deadline(tmp_path):
    setup_inputs(tmp_path)
    assert late.due(tmp_path,before(270))
    assert late.create(tmp_path,GAME,before(285)) is None
    assert late.create(tmp_path,GAME,before(119)) is None
    assert late.create(tmp_path,dict(GAME,home_goal_count=0),before(270)) is None
    assert late.create(tmp_path,dict(GAME,status="Live"),before(270)) is None
    assert late.create(tmp_path,dict(GAME,scheduled_time_utc=late.BEGIN.isoformat()),
                       late.BEGIN-dt.timedelta(minutes=3)) is None
    raw = json.dumps([GAME]).encode()
    now = iter([before(121),before(119)])
    late.issue(tmp_path,raw,lambda:next(now))
    path = tmp_path/late.FOLDER/f"pick-{GID}.json"
    assert not path.exists()
    late.issue(tmp_path,raw,lambda:before(250))
    assert not late.due(tmp_path,before(200))
    pick = json.loads(path.read_bytes())
    assert pick["goalie"] < .5 < pick["joint"]
    late.issue(tmp_path,raw,lambda:before(170))
    assert pick==json.loads(path.read_bytes())
    reconstruct(tmp_path,pick,raw)
    with pytest.raises(ValueError):
        reconstruct(tmp_path,dict(pick,joint=.8),raw)
    with pytest.raises(ValueError):
        reconstruct(tmp_path,dict(pick,issued=before(119).isoformat()),raw)
    final = dict(GAME,home_goal_count=1,away_goal_count=3,verified_stats=True,provider_final=True)
    report = late.grade([final,dict(final,game_id=GID+1)],{GID:pick})
    assert report["goalie_fixed"]==1 and report["accuracy"]["goalie"]==.5
    assert report["missing"]==[GID+1]


def test_unverified_starter_cannot_change_forecast(tmp_path):
    setup_inputs(tmp_path)
    path = next((tmp_path/"lineups"/KEY).glob("*.json"))
    obs = json.loads(path.read_bytes())
    obs["roster"]["away"][0]["player"] = 5
    late.save(path,obs,True)
    assert late.create(tmp_path,GAME,before(260)) is None
    pick = late.create(tmp_path,GAME,before(210))
    assert pick["player_evidence"] is None
    assert pick["goalie"]==pick["opportunity"]==pick["joint"]
