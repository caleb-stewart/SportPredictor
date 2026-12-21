import numpy as np
import pandas as pd
import pytest
from scipy.stats import skellam

from scripts.nhl_scoring_process import CLOCK, FIELDS, estimate, simulate, summarize


def test_chain_matches_independent_goal_counts():
    rates = np.full((3, 2, 5, 2), 3.)
    rates[0, :, :, 0] = 4.
    rates[1] = rates[0, :, :, ::-1]
    p = simulate(rates)
    expected = skellam.sf(0, 4, 3)+.5*skellam.pmf(0, 4, 3)
    np.testing.assert_allclose(p, [expected, 1-expected, .5], rtol=0, atol=1e-9)
    rates[0, 0, 0, 0] = -1
    with pytest.raises(ValueError):
        simulate(rates)


def test_interval_uses_score_before_goal_and_splits_final_minutes():
    date = "2026-12-12"
    games = pd.DataFrame([[date, "A", "B", 1, 2, "OT"]], columns=FIELDS)
    games.game_date = pd.to_datetime(games.game_date)
    events = pd.DataFrame([[0, date, 3, "17:00:00", "B", "goal", 3],
                           [0, date, 1, "10:00:00", "A", "goal", 1],
                           [0, date, 3, "16:00:00", "B", "shot-on-goal", 2]],
                          columns=CLOCK+["event_id"])
    hours, counts, valid = summarize(games, events)
    assert valid[0]
    np.testing.assert_allclose(hours[0]*60, [[0, 0, 10, 45, 0], [0, 0, 3, 2, 0]])
    np.testing.assert_allclose(counts[0, 1, 3, 1], [1, .2])
    assert counts[0, 0, 2, 0, 0] == 1
    for col, value in [("event_id", 1), ("owner_team", "C"), ("game_date", "2026-12-02"),
                       ("event_type", "shot-on-goal")]:
        changed = events.copy()
        changed.loc[0, col] = value
        assert not summarize(games, changed)[2][0]
    assert not summarize(games, events.iloc[:0])[2][0]


def test_day_predictions_precede_results_and_invalid_games_never_update():
    games = pd.DataFrame(dict(year=2026, game_date=pd.date_range("2026-12-01", periods=7).repeat(2),
                              home_team_id=[1, 3]*7, away_team_id=[2, 4]*7))
    hours = np.zeros((14, 2, 5))
    hours[:, :, 2] = [55/60, 5/60]
    counts = np.zeros((14, 2, 5, 2, 2))
    valid = np.ones(14, bool)
    base, ready = estimate(games, hours, counts, valid)
    assert ready.tolist() == [False]*10+[True]*4
    counts[10, 1, 2, 0, :] = [2, .2]
    new, _ = estimate(games, hours, counts, valid)
    np.testing.assert_array_equal(base[:12], new[:12])
    assert new[12, 0, 0, 2, 0] > base[12, 0, 0, 2, 0]
    # Last five minutes cannot change early team ratings. Both clubs
    # receive the same league-rate change in this variant.
    np.testing.assert_allclose(new[12, 3], new[13, 3])
    valid[10] = False
    ignored, _ = estimate(games, hours, counts, valid)
    counts[:] = 0
    np.testing.assert_array_equal(ignored, estimate(games, hours, counts, valid)[0])
