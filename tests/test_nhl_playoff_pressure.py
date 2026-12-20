import numpy as np
import pandas as pd
import pytest

from scripts.nhl_playoff_pressure import design, divisions, qualify


def test_playoff_formats_and_unbalanced_divisions():
    for year in range(2015, 2027):
        groups = divisions(year)
        assert len(set(sum(groups, []))) == sum(map(len, groups))
        scores = np.arange(sum(map(len, groups)))[None, :]
        teams, leaders = qualify(scores, list(map(len, groups)), year == 2020)
        assert teams.sum() == 16 and leaders.sum() == 4
        n = 0
        for i, group in enumerate(groups):
            assert teams[0, n:n+len(group)].sum() == (4 if year == 2020 else 3 + 2*(i % 2))
            n += len(group)


def test_standings_cannot_see_results_on_the_same_date():
    games = pd.DataFrame(dict(year=2026, game_date=pd.date_range("2026-10-01", periods=3).repeat(2),
                              home_team=["BOS", "NYR"]*3, away_team=["MTL", "COL"]*3,
                              home_win=[1, 0]*3, period_ending="REG"))
    *_, before = design(games, draws=64)
    games.loc[2, "home_win"] = 0
    *_, after = design(games, draws=64)
    np.testing.assert_array_equal(before[:4], after[:4])
    np.testing.assert_array_equal(before[::2, 0, 4], [84, 83, 82])
    assert np.any(before[4:] != after[4:])
    assert (before[:, :, [1, 3]] >= 0).all()
    games.loc[1, "home_team"] = "BOS"
    with pytest.raises(ValueError):
        design(games)
