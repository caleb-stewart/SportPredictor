import numpy as np
import pandas as pd
import pytest

from scripts.nhl_shot_context import audited, histories, summarize


def test_goal_accounting_aliases_empty_net_and_bad_game_quarantine():
    games = pd.DataFrame(dict(home_team="NJD", away_team="TOR", winning_team="NJD", home_score=2,
                              away_score=1, period_ending="SO"), index=[1, 2, 3])
    shots = pd.DataFrame(dict(game_id=[1, 1, 2, 2, 3, 3], id=[1, 2, 1, 1, 1, 2], homeTeamCode="N.J",
                              awayTeamCode="TOR", teamCode=["N.J", "TOR"]*3, goal=1, period=1,
                              homeTeamGoals=[0, 1, 0, 1, 0, 0], awayTeamGoals=0, isHomeTeam=[1, 0]*3,
                              homeSkatersOnIce=5, awaySkatersOnIce=5, homeEmptyNet=[0, 1]*3,
                              awayEmptyNet=0, shotOnEmptyNet=0))
    assert audited(shots, games).index.tolist() == [0]
    shots.loc[0, "homeTeamCode"] = "XXX"
    assert audited(shots, games).empty


def test_shot_summaries_do_not_affect_same_or_earlier_picks():
    games = pd.DataFrame(dict(game_date=pd.date_range("2024-01-01", periods=8), home_team_id=1,
                              away_team_id=2, year=2023))
    x = pd.DataFrame(dict(game_id=np.repeat([0, 1, 2, 4, 5, 6, 7], 2), isHomeTeam=[0, 1]*7,
                          homeSkatersOnIce=5, awaySkatersOnIce=5, period=1, homeTeamGoals=0,
                          awayTeamGoals=0, goal=0, shotDistance=15, shotRebound=0))
    box = summarize(x, np.tile([.05, .2], 7))
    inputs, enough = histories(games, box)
    assert enough.tolist() == [False]*6 + [True]*2
    assert np.isclose(inputs["close"][6, 0], .15)
    box.loc[6] *= 3
    modified, _ = histories(games, box)
    np.testing.assert_array_equal(modified["combined"][:7], inputs["combined"][:7])
    assert not np.allclose(modified["combined"][7], inputs["combined"][7])
    with pytest.raises(ValueError):
        histories(games.iloc[::-1], box)
