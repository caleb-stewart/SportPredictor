import datetime as dt

import numpy as np
import pandas as pd
import pytest

from scripts.nhl_consensus import MODEL, SPEC, save
from scripts.nhl_period_trial import advance, create, grade
from scripts.nhl_regulation import VARIANTS, forecast, signals


def test_same_game_label_and_ending_do_not_change_forecast():
    dates = pd.date_range("2017-12-01", periods=40)
    games = pd.DataFrame(dict(game_date=dates, year=dates.year, home_team_id=1, away_team_id=2,
                              home_win=np.arange(40) % 2, home_score=1 + np.arange(40) % 2,
                              away_score=2 - np.arange(40) % 2, period_ending=["SO", "REG", "OT", "SO", "REG", "OT", "REG", "REG"]*5,
                              likelihood=.52))
    before = forecast(games)
    games.loc[35:, "period_ending"] = "SO"
    games.loc[35:, "home_win"] = 1 - games.loc[35:, "home_win"]
    games.loc[35:, ["home_score", "away_score"]] = games.loc[35:, ["away_score", "home_score"]].to_numpy()
    pd.testing.assert_frame_equal(before.loc[:35, VARIANTS], forecast(games).loc[:35, VARIANTS])


def test_replay_and_live_features_match_for_all_paths():
    dates = pd.date_range("2026-10-01", periods=40)
    games = pd.DataFrame(dict(game_date=dates, year=2026, home_team_id=1, away_team_id=2,
                              home_win=np.arange(40) % 2, home_score=1 + np.arange(40) % 2,
                              away_score=2 - np.arange(40) % 2, period_ending=["SO", "REG", "OT", "SO", "REG", "OT", "REG", "REG"]*5,
                              likelihood=.52))
    spec = {"through": "2026-09-30", "state": {"1": [0.]*7, "2": [0.]*7}}
    rows = [dict(home_team_id=1, away_team_id=2, game_date=str(g.game_date.date()), ending=g.period_ending,
                 home_goal_count=g.home_score, away_goal_count=g.away_score, verified_stats=True,
                 provider_final=True, provider_pending_final=False) for g in games.itertuples()]
    advance(spec, rows, rows[-1]["game_date"])
    for k, state in signals(games.iloc[:-1], return_state=True).items():
        np.testing.assert_allclose(spec["state"][k], state, atol=1e-12, rtol=0)
    with pytest.raises(ValueError):
        advance(spec, rows, spec["through"])


def test_pregame_receipt_and_missing_games(tmp_path):
    now = dt.datetime(2026, 12, 19, 20, tzinfo=dt.UTC)
    game = dict(game_id=2026020569, league_id=4, game_date="2026-12-19", home_team_id=1, away_team_id=2,
                scheduled_time_utc=(now + dt.timedelta(minutes=30)).isoformat(), status="Scheduled",
                provider_final=False, provider_pending_final=False)
    record = dict(game, model=MODEL, spec=SPEC, issued=now.isoformat(), features_through="2026-12-18",
                  probabilities={"likelihood": .49})
    spec = dict(through="2026-12-18", state={"1": [0.]*7, "2": [0.]*7}, constant=.1, weights=[1.]*7)
    pick = create(spec, game, record, now, "test")
    assert pick["single"] > .5
    assert not create(spec, dict(game, status="Live"), record, now, "test")
    assert not create(spec, game, record, now + dt.timedelta(minutes=21), "test")
    assert not create(spec, game, dict(record, away_team_id=7), now, "test")
    save(tmp_path / "pick-2026020569.json", pick)
    final = dict(game, provider_final=True, home_goal_count=3, away_goal_count=2, verified_stats=True)
    result = grade(tmp_path, [final, dict(final, game_id=8)])
    assert result["accuracy"] == {"single": .5, "baseline": 0.}
    assert result["missing"] == [8] and result["changed"] == 1
