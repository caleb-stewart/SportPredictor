import pandas as pd
import numpy as np
import pytest

from scripts.nhl_referee_history import History,pairs,pp


def test_pairs_omit_same_day_double_assignments_and_incomplete_crews():
    frame = pd.DataFrame(dict(year=2026,game_date=pd.Timestamp("2026-12-01")),index=[1,2,3,4])
    assignments = pd.DataFrame(dict(game_date="2026-12-01",season=20262027,role="referee",
                                    game_id=[1,1,2,2,3,3,4],name=list("abacdef")))
    assert pairs(assignments,frame) == {3:("d","e")}
    with pytest.raises(ValueError):
        pairs(assignments.assign(season=20252026),frame)


@pytest.mark.parametrize("method",["shared","types","sides"])
def test_crew_is_never_used_until_after_game(method):
    frame = pd.DataFrame(dict(year=2026,game_date=pd.date_range("2026-10-01",periods=10),
                              home_team_id=1,away_team_id=2))
    calls = {i:[[6,2,1],[4,3,1]] for i in range(10)}
    boxes = {i:np.array([[.8,1,240],[.1,0,120]]) for i in range(10)}
    crews = dict.fromkeys(range(10),("a","b"))
    unadjusted = pp.design(frame,boxes,calls)
    original = pp.design(frame,boxes,calls,after_game=History(crews,"original"))
    for a,b in zip(unadjusted,original,strict=True):
        np.testing.assert_array_equal(a,b)
    first = History(crews,method)
    old = pp.design(frame,boxes,calls,after_game=first)
    other = History({**crews,6:("c","d")},method)
    new = pp.design(frame,boxes,calls,after_game=other)
    np.testing.assert_array_equal(old[0][:7],new[0][:7])
    assert first.errors[6] == other.errors[6]
    assert first.errors[7] != other.errors[7]
    assert not np.allclose(old[0][7:],new[0][7:])
