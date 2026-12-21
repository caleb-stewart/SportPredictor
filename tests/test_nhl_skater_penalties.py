import numpy as np
import pandas as pd

from scripts.nhl_skater_penalties import CREDITS, changes, project


def test_credits_do_not_affect_same_game_or_day_and_summers_reset_deployment():
    games = pd.DataFrame(dict(year=[2025]*10+[2026]*2,
                              game_date=pd.date_range("2026-02-01", periods=6).repeat(2),
                              home_team_id=[1, 3]*6, away_team_id=[2, 4]*6))
    rows = [(i, side, player, 1000, 0, 0) for i, row in games.iterrows()
            for side, player in [("home", row.home_team_id), ("away", row.away_team_id)]]
    rosters = pd.DataFrame(rows, columns=["game_id", "home_away", "player_id", "seconds", *CREDITS])
    calls = {i:[[0, 0, 0], [0, 0, 0]] for i in games.index}
    base, _, rates, ready = project(games, rosters, calls)
    assert ready.tolist() == [False]*6+[True]*4+[False]*2
    rosters.loc[12, CREDITS[0]] = 2
    rosters.loc[13, CREDITS[1]] = 2
    calls[6][0][0] = 2
    new, _, alternate, _ = project(games, rosters, calls)
    np.testing.assert_array_equal(new[:8], base[:8])
    np.testing.assert_array_equal(alternate[:8], rates[:8])
    assert alternate[8, 0, 0, 0] > rates[8, 0, 0, 0]
    assert alternate[8, 1, 0, 1] > rates[8, 1, 0, 1]
    assert alternate[8, 0, 0, 1] == rates[8, 0, 0, 1]


def test_count_calibration_ignores_outcomes_from_test_year_and_missing_labels():
    years = np.array([2024]*501+[2025]*3)
    prediction = np.full((len(years), 2), 2.)
    actual = prediction.copy()
    actual[:, 0] += 1
    actual[0] = np.nan
    x = np.zeros((len(years), 2, 2))
    x[:, 0, 0] = 1
    ready = np.ones(len(years), bool)
    ready[-1] = False
    first = changes(years, prediction, actual, x, ready)
    assert first[501, 0] > 0 and first[501, 1] < 0
    assert not first[:501].any() and not first[-1].any()
    actual[-3:] += 3
    np.testing.assert_array_equal(first, changes(years, prediction, actual, x, ready))
