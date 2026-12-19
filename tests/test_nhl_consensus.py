import datetime as dt
from urllib.error import HTTPError

import pytest

from scripts.nhl_consensus import MODEL, SPEC, delay, extract, freeze, review, save
from services.pregame_consensus import MARKET, quote

START = dt.datetime(2026, 12, 20, tzinfo=dt.UTC)
NOW = START - dt.timedelta(minutes=45)
GAME = dict(game_id=2026020590, game_date="2026-12-19", scheduled_time_utc=START.isoformat(),
            home_team_id=1, away_team_id=2, league_id=4, provider_final=False, provider_pending_final=False)
RECORD = dict(GAME, issued=(NOW - dt.timedelta(hours=1)).isoformat(), model=MODEL, spec=SPEC,
              probabilities={"likelihood": .47}, features_through="2026-12-18")


def sample():
    def team(i, price):
        return dict(id=i, odds=[dict(description=MARKET, value=price)])
    return dict(bettingPartner=dict(name="DraftKings", country="USA"), lastUpdatedUTC=NOW.isoformat(),
                games=[dict(gameId=GAME["game_id"], gameType=2, startTimeUTC=START.isoformat(),
                            homeTeam=team(1, -150), awayTeam=team(2, 130))])


def test_pregame_cutoff_and_identity():
    assert extract(sample(), GAME, "US", NOW) == pytest.approx(.6 / (.6 + 100/230))
    assert not extract(sample(), GAME, "US", START)
    assert not extract(sample(), dict(GAME, away_team_id=3), "US", NOW)
    assert not extract(sample(), GAME, "CAN", NOW)
    assert not extract(sample(), GAME, "US", NOW - dt.timedelta(seconds=1))
    feed = sample()
    feed["games"] *= 2
    assert not extract(feed, GAME, "US", NOW)
    for bad in (float("nan"), 0, 1.4, -9999):
        assert not quote(bad, 130, NOW, START)
    assert not quote(-150, 130, START, START)
    assert not quote(-150, 130, NOW - dt.timedelta(hours=6), START)
    assert delay(HTTPError("", 429, "", {"Retry-After": "7200"}, None), 0) == 7200


def test_immutable_all_game_record(tmp_path):
    pick = freeze(GAME, RECORD, {"US": (sample(), NOW, "source")}, NOW)
    assert pick["predictions"]["market"] > .5
    assert set(freeze(GAME, RECORD, {}, NOW)["predictions"].values()) == {.47}
    assert not freeze(GAME, RECORD, {}, START)
    assert not freeze(GAME, dict(RECORD, features_through=GAME["game_date"]), {}, NOW)
    path = tmp_path / f"pick-{GAME['game_id']}.json"
    save(path, pick)
    with pytest.raises(FileExistsError):
        save(path, {})
    assert review(tmp_path, [GAME])["finals"] == 0
    final = dict(GAME, home_goal_count=3, away_goal_count=2, provider_final=True, verified_stats=True)
    result = review(tmp_path, [final, dict(final, game_id=1), dict(final, game_id=2, provider_pending_final=True)])
    assert result["covered"] == 1 and result["finals"] == 2 and result["missing"] == [1]
    assert result["accuracy"]["market"] == .5 and result["accuracy"]["likelihood"] == 0
