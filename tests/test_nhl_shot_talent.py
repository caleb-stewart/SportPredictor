import numpy as np
import pandas as pd
import pytest

from scripts.nhl_shot_talent import contributions, histories, rotation


def test_opposite_goalie_credit_unknowns_and_consecutive_days():
    x = pd.DataFrame(dict(game_id=1, goal=[0, 1], isHomeTeam=[1, 0],
                          shooterPlayerId=[8000001, None], goalieIdForShot=[8000002, 8000003]))
    entries = contributions(x, np.array([.1, .2]))
    assert entries.loc[(1, True, 0, 8000001), "score"] == -.1
    assert entries.loc[(1, False, 1, 8000002), "score"] == .1
    assert entries.loc[(1, False, 0, 0), "score"] == .8
    assert entries.loc[(1, True, 1, 8000003), "score"] == -.8
    previous = [(None, [(1,)], pd.Timestamp("2023-01-02")), (None, [(2,)], pd.Timestamp("2023-01-04"))]
    assert rotation(previous, pd.Timestamp("2023-01-05"), {1: 0, 2: 1}) == .2
    assert rotation(previous, pd.Timestamp("2023-01-06"), {1: 0, 2: 1}) == .5


def test_observed_goalies_and_finishing_only_change_later_features():
    games = pd.DataFrame(dict(game_date=pd.date_range("2023-02-01", periods=7), home_team_id=1,
                              away_team_id=2, year=2022))
    x = pd.DataFrame(dict(game_id=np.repeat(games.index, 2), isHomeTeam=[1, 0]*7,
                          shooterPlayerId=[8000001, 8000002]*7, goalieIdForShot=[8000003, 8000004]*7,
                          goal=[1, 0]*7))

    def replay():
        return histories(games, contributions(x, np.full(len(x), .1)))

    first, enough = replay()
    assert enough.tolist() == [False]*5 + [True]*2
    assert first["joint"][5].min() > 0
    x.loc[10:, "goalieIdForShot"] = 8000005
    x.loc[10:, "goal"] = 0
    revised, _ = replay()
    np.testing.assert_array_equal(first["joint"][:6], revised["joint"][:6])
    assert first["rotation"][6] != revised["rotation"][6]
    games.loc[6, "game_date"] = games.loc[5, "game_date"]
    with pytest.raises(ValueError):
        replay()
