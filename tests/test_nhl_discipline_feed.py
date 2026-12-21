from urllib.error import HTTPError
import json

import numpy as np
import pandas as pd
import pytest

from scripts import nhl_discipline_feed as d


def plays():
    common = dict(game_id=2026020001,season="20262027",season_type="R",game_date="2026-10-02",
                  home_abbr="BOS",away_abbr="TOR",home_score=0,away_score=0,
                  event_type="FACEOFF",period=1,period_time="00:00",event_team_abbr="BOS",
                  event_team_type="home",x_fixed=25,secondary_type=None,penalty_minutes=None,
                  event_player_2_id=None)
    away = dict(event_team_type="away",event_team_abbr="TOR")
    minor = dict(event_type="PENALTY",secondary_type="hooking",penalty_minutes=2,event_player_2_id=77)
    rows = [common, dict(common,**away), dict(common,**minor,period_time="00:40"),
            dict(common,**minor,**away,period_time="04:10"),dict(common,**minor,period_time="04:10"),
            dict(common,**minor,**away,period_time="09:40"),
            dict(common,period=5,event_type="GOAL"),dict(common,period=5,event_type="GAME_END")]
    return pd.DataFrame(rows).assign(event_id=range(len(rows)))


def test_shootout_and_coincident_calls_are_handled():
    pytest.importorskip("pyarrow")
    rows = plays()
    data = d.convert(rows.to_parquet(index=False))
    assert data.home_score.iloc[0] == 1 and data.away_score.iloc[0] == 0
    assert data[d.FIELDS].iloc[0].tolist() == [1,1,0,1,1,1,1,1]
    with pytest.raises(ValueError, match="No verified final"):
        d.convert(rows.drop(index=6).to_parquet(index=False))
    with pytest.raises(ValueError):
        d.convert(rows.assign(event_id=1).to_parquet(index=False))


def test_only_add_verified_missing_games_and_reject_conflict():
    games = pd.DataFrame(dict(game_date=pd.Timestamp("2026-10-02"),home_team="BOS",away_team="TOR",
                              home_score=2,away_score=1),index=[1,2,3,4])
    data = pd.DataFrame(1,index=[1,2,3,4],columns=d.FIELDS).assign(
        home_abbr="BOS",away_abbr="TOR",game_date="2026-10-02",home_score=2,away_score=1)
    history = pd.DataFrame(1.,index=[1],columns=d.KEYS)
    data.loc[3,"home_score"] = 0
    result = d.supplement(history,data,games.iloc[:3])
    assert result.index.tolist() == [1,2]
    np.testing.assert_array_equal(result.iloc[0],history.iloc[0])
    data.loc[1,d.FIELDS[0]] = 2
    with pytest.raises(ValueError,match="disagree"):
        d.supplement(history,data,games)


def test_cooldown_is_retained_across_days(tmp_path,monkeypatch):
    calls = []
    def limited(url):
        calls.append(url)
        raise HTTPError(url,429,"slow",{"Retry-After":"180000"},None)
    monkeypatch.setattr(d,"download",limited)
    for day in ["2026-12-21","2026-12-21","2026-12-22"]:
        d.refresh(tmp_path,day)
    assert calls == [d.INFO]
    assert json.loads((tmp_path/"state.json").read_bytes())["status"] == 429


def test_only_fetch_when_an_earlier_confirmed_game_is_absent(tmp_path):
    import hashlib
    pytest.importorskip("pyarrow")
    for folder in ("slates","events"):
        (tmp_path/folder).mkdir()
    final = dict(game_id=1,game_date="2026-12-20",provider_final=True,
                 provider_pending_final=False,verified_stats=True)
    games = [final,dict(final,game_id=2,verified_stats=False),dict(final,game_id=3,game_date="2026-12-21")]
    (tmp_path/"slates/2026-12-21.json").write_text(json.dumps(games))
    assert d.missing_primary(tmp_path,"2026-12-21") == {1}
    payload = pd.DataFrame({"game_id":[1]}).to_parquet(index=False)
    (tmp_path/"events/primary.parquet").write_bytes(payload)
    info = dict(file="primary.parquet",digest=hashlib.sha256(payload).hexdigest())
    (tmp_path/"events/2026-12-21.json").write_text(json.dumps(info))
    assert not d.missing_primary(tmp_path,"2026-12-21")
