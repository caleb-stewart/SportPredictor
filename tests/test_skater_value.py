import copy

import pandas as pd
import pytest

from services.skater_value import METHODS, Prior, learn, movement, prior_season, replay, scoring_box


def test_equal_turnover_costs_more_for_a_departing_scorer():
    prior = Prior(0.4, {1: 0.8, 2: 0.1, 3: 0.6}, {1: [{1: 0, 2: 0}] * 8})
    star = movement(prior, 1, [{1: 0, 4: 0}] * 3)
    depth = movement(prior, 1, [{2: 0, 4: 0}] * 3)
    transfer = movement(prior, 1, [{2: 0, 3: 0}] * 3)
    assert star.count == depth.count == transfer.count
    assert star.retained > depth.retained
    assert star.net > depth.net
    assert depth.lost == transfer.lost
    assert transfer.net > depth.net
    assert depth.neutral > depth.net
    assert transfer.neutral == transfer.net
    assert depth.lost + depth.retained == pytest.approx(depth.before)
    assert movement(prior, 1, [{1: 1, 2: 0}] * 3).net == 0
    assert movement(prior, 2, [{1: 1}] * 3) is None
    assert movement(prior, 1, [{1: 1}, None, None]) is None


def test_prior_uses_fixed_window_and_shrinks_sparse_scorers():
    games = [{1: 1, 2: 0}] * 35 + [{1: 1, 3: 2}]
    prior = prior_season({1: [{1: 500}] + games})
    assert prior.mean == pytest.approx(38 / 72)
    assert prior.mean < prior.rates[3] < prior.rates[1] < 1
    assert prior_season({1: games[:-1]}) is None
    assert prior_season({1: games[:29] + [None] * 7}) is None
    missing = prior_season({1: games[:33] + [None] * 3})
    assert movement(missing, 1, [{1: 1}] * 3) is None


def test_invalid_assists_exclude_box():
    team = {"skaters": [{"id": 1, "goals": 1, "assists": 0}, {"id": 2, "goals": 0, "assists": 1}]}
    box = {"home": team, "away": team}
    assert scoring_box(box)["home"] == {1: 1, 2: 0.5}
    team["skaters"][0]["assists"] = 1
    assert scoring_box(box) is None
    team["skaters"][0]["assists"] = 0
    team["skaters"].extend([{"id": i, "goals": 0, "assists": 1} for i in [3, 4]])
    assert scoring_box(box) is None


def test_adjustment_waits_for_both_teams_and_ignores_later_boxes():
    dates = list(pd.date_range("2025-02-01", periods=36)) + list(pd.date_range("2025-10-01", periods=6))
    games = pd.DataFrame(
        {
            "game_date": dates,
            "game_id": range(42),
            "year": [2024] * 36 + [2025] * 6,
            "home_team_id": 1,
            "away_team_id": 2,
        }
    )
    picks = games.set_index("game_id")[["year", "game_date"]].assign(v4=0.53, home_win=0)
    boxes = {i: {"home": {1: 1, 2: 0} if i < 36 else {2: 0, 5: 0}, "away": {3: 1, 4: 0}} for i in range(42)}
    frame, teams, _ = replay(games, boxes, picks)
    assert len(teams) == 2
    assert not frame.loc[:38, "eligible"].any()
    assert frame.loc[39, "eligible"] and frame.loc[39, "net"] < 0.53
    assert frame.loc[39, "net"] < frame.loc[40, "net"]
    changed = copy.deepcopy(boxes)
    changed[36]["home"][2] = 7
    changed[39]["home"] = {1: 1, 2: 0}
    changed[40] = {}
    other, _, _ = replay(games, changed, picks)
    pd.testing.assert_frame_equal(frame, other)
    changed[36] = changed[37] = {}
    missing, _, _ = replay(games, changed, picks)
    for name in (*METHODS, "learned"):
        assert missing[name].equals(picks.v4)
    games.loc[2, "game_date"] = dates[1]
    with pytest.raises(ValueError, match="same-day"):
        replay(games, boxes, picks)


def test_fitted_slope_only_sees_eligible_prior_seasons():
    frame = pd.DataFrame(
        {
            "year": [2024] * 402 + [2025] * 2,
            "game_date": pd.date_range("2024-01-01", periods=404),
            "v4": 0.5,
            "home_win": [0, 1] * 202,
            "discounted_net": [-1, 1] * 202,
            "eligible": True,
        }
    )
    frame.loc[401, "eligible"] = False
    frame.loc[401, "discounted_net"] = 0
    pred, fits = learn(frame)
    assert fits["2024"]["slope"] is None and pred.iloc[:402].eq(0.5).all()
    assert fits["2025"]["training_games"] == 401
    assert pred.iloc[402] < 0.5 < pred.iloc[403]
    frame.loc[402:, "home_win"] = [1, 0]
    pd.testing.assert_series_equal(pred, learn(frame)[0])
    frame.loc[399:401, "eligible"] = False
    assert learn(frame)[1]["2025"]["slope"] is None


def test_probability_intervals_are_paired_and_lower_is_better():
    from scripts.skater_value_replay import probability_intervals

    frame = pd.DataFrame(
        {
            "v4": [0.5] * 2,
            "net": [0.75, 0.25],
            "home_win": [1, 0],
            "game_date": pd.to_datetime(["2025-02-02", "2025-03-10"]),
        }
    )
    assert probability_intervals(frame)["brier"] == pytest.approx([-0.1875, -0.1875])
    frame["net"] = frame.v4
    assert probability_intervals(frame)["log_loss"] == [0, 0]
