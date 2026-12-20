import datetime as dt
import json
from urllib.error import HTTPError

import pytest

from scripts import nhl_combination_trial as nine, nhl_expanded_trial as trial, nhl_expanded_feeds as feeds
from scripts.nhl_consensus import MODEL, SPEC, VERSION, save
from scripts.nhl_disagreement import MODELS
from scripts.nhl_expanded_inputs import upcoming
from scripts import nhl_expanded_verify as verify
from scripts.nhl_refresh_trial import BEGIN, digest

GID = 2026020577
DAY = "2026-12-20"
GAME = dict(game_id=GID, game_date=DAY, home_team_id=1, away_team_id=2,
            scheduled_time_utc=BEGIN.isoformat(), status="Scheduled", league_id=4,
            provider_final=False, provider_pending_final=False, home_goal_count=None, away_goal_count=None)
EXTRA = dict(replace_slow_win=.53, slow_credit=.55, style=0., discipline=0.,
             weighted=0., quality=.1, overall=.3)
MIX = dict(columns=MODELS, weights={"pooled":{"2026":[1/14]*14}})


def test_slate_rejects_scores_and_ambiguous_fixtures():
    assert "home_win" not in upcoming([GAME], DAY)
    for games in [[dict(GAME, home_goal_count=1)], [GAME, GAME],
                  [GAME, dict(GAME, game_id=GID+1)], [dict(GAME, league_id=1)]]:
        with pytest.raises(ValueError):
            upcoming(games, DAY)


def test_full_and_split_agree_with_frozen_rules():
    record = dict(inputs=dict.fromkeys(nine.NAMES, .52), full=.63, route="unanimous")
    p, half, route = trial.predict(record, EXTRA, MIX)
    assert p == .63 and half == pytest.approx(trial.update(.63, .2)) and route == "unanimous"
    p, half, route = trial.predict(record, dict(EXTRA, discipline=-2), MIX)
    assert p < .5 < half and route == "split"
    with pytest.raises(ValueError):
        trial.predict(record, dict(EXTRA, quality=float("nan")), MIX)


def test_issue_verify_fallback_and_grade(tmp_path):
    dataset = tmp_path
    tmp_path = dataset/verify.DAILY
    tmp_path.mkdir(parents=True)

    def before(minutes):
        return BEGIN-dt.timedelta(minutes=minutes)
    issued = before(55).isoformat()
    for folder in ("online-picks", "elo-trial", "nhl-period-trial", "nhl-penalty-trial",
                   "nhl-combination-trial", "nhl-expanded-trial"):
        (tmp_path/folder).mkdir()
    old, folder = tmp_path/"nhl-combination-trial", tmp_path/"nhl-expanded-trial"
    base = dict(GAME, issued=issued, model=MODEL, spec=SPEC, features_through="2026-12-19",
                probabilities=dict.fromkeys(nine.NAMES[:5], .52))
    save(tmp_path/f"online-picks/nhl-{GID}.json", base)
    spec = dict(through="2026-12-14", history={}, weights=[1/9]*9, timing=[0.]*20)

    def observe(minutes):
        return trial.create(tmp_path, folder, GAME, spec, MIX, before(minutes))

    assert observe(30) is None and observe(9) is None
    assert observe(15)["route"] == "fallback_base"
    save(tmp_path/f"elo-trial/nhl-{GID}.json", dict(base, scheduled=BEGIN.isoformat(), league="nhl",
         model_sha256=MODEL, spec=nine.ELO, probabilities={"v4": .52, "linked__svm": .42, "k10_r50__svm": .41}))
    shared = dict(base, baseline=.52, base_version=VERSION, base_issued=issued)
    save(tmp_path/f"nhl-period-trial/pick-{GID}.json", dict(shared, digest=nine.REGULATION, single=.44))
    save(tmp_path/f"nhl-penalty-trial/pick-{GID}.json", dict(shared, digest=nine.PENALTY, penalty=.43))
    raw = json.dumps([GAME]).encode()
    save(old/(digest(raw)+".json"), {"rows":raw.decode()})
    prior = dict(nine.create(tmp_path, GAME, spec, [GAME], before(40)), schedule=digest(raw))
    save(old/f"pick-{GID}.json", prior)
    assert observe(15)["route"] == "fallback_nine"
    packet = dict(day=DAY, through="2026-12-19", issued=issued,
                  coverage=dict.fromkeys(["shots", "events", "teams"], {"through":"2026-12-18"}),
                  games={str(GID):dict(GAME, values=EXTRA)})
    path = folder/f"inputs-{DAY}.json"
    save(path, packet)
    pick = observe(30)
    assert pick["route"] == "split" and pick["reference"] < .5 < pick["half"]
    assert observe(45) is None
    stamped = dict(pick, schedule=digest(raw))
    verify.check_pick(dataset, spec, MIX, stamped, raw)
    with pytest.raises(ValueError, match="Prediction changed"):
        verify.check_pick(dataset, spec, MIX, dict(stamped, half=.4), raw)
    with pytest.raises(ValueError, match="schedule"):
        verify.check_pick(dataset, spec, MIX, stamped, raw+b" ")
    archive = json.dumps(dict(packet, schedule=digest(raw))).encode()
    assert verify.check_packet(archive, archive, raw) == 1
    with pytest.raises(ValueError, match="changed"):
        verify.check_packet(archive, archive+b" ", raw)
    for bad in [dict(packet, through=DAY), dict(packet, issued=before(11).isoformat()),
                dict(packet, coverage=dict(packet["coverage"], shots=dict(through="2026-12-16"))),
                dict(packet, games={str(GID):dict(GAME, home_team_id=3, values=EXTRA)})]:
        save(path, bad, True)
        assert observe(30) is None and observe(15)["route"] == "fallback_nine"
    save(old/f"pick-{GID}.json", dict(prior, full=.5), True)
    assert observe(15)["route"] == "fallback_base"
    save(folder/f"pick-{GID}.json", pick)
    final = dict(GAME, provider_final=True, verified_stats=True, home_goal_count=2, away_goal_count=1)
    scores = trial.grade(folder, [final, dict(final, game_id=GID+1), dict(final, game_id=GID+2, verified_stats=False)])
    assert scores["accuracy"]["half"] == .5 and scores["accuracy"]["reference"] == 0.
    assert scores["missing"] == [GID+1] and scores["pending"] == [GID+2]


def test_feed_retries_respect_cooldown(tmp_path, monkeypatch):
    calls = []
    def limited(url):
        calls.append(url)
        raise HTTPError(url, 429, "slow", {"Retry-After":"180000"}, None)
    monkeypatch.setattr(feeds, "download", limited)
    for day in [DAY, DAY, "2026-12-21"]:
        feeds.refresh(tmp_path, "shots", day, {GID}, 0)
    assert calls == [feeds.SHOTS]
    assert json.loads((tmp_path/"state.json").read_bytes())["until"] > feeds.time.time()+179990
