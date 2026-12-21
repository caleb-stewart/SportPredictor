from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from scripts.nhl_opponent_graph import decompose, design, paths


def test_paths_exclude_direct_edge_and_repeated_vertices():
    rng = np.random.default_rng(27)
    m = rng.normal(size=(2,6,6))
    m -= m.transpose(0,2,1).copy()
    expected = np.zeros_like(m)
    for i,k,l,j in permutations(range(6),4):
        expected[:,i,j] += m[:,i,k]*m[:,k,l]*m[:,l,j]
    np.testing.assert_allclose(paths(m),expected,atol=1e-12)


def test_cycle_has_no_transitive_strength():
    m = np.array([[[0,1,-1],[-1,0,1],[1,-1,0]]],dtype=float)
    ratings, residual = decompose(m,np.abs(m))
    np.testing.assert_allclose(ratings,0.)
    np.testing.assert_allclose(residual,m/4)


def test_held_date_and_opposite_venue():
    frame = pd.DataFrame(dict(year=2026,game_date=pd.date_range("2026-01-01",periods=10).repeat(2),
                              home_team_id=[1,3]*10,away_team_id=[2,4]*10))
    x = np.ones((20,4))
    x[2,1] = np.nan
    base,ready = design(frame,x)
    assert not ready[:10].any() and ready[10:].all()
    assert 0 < base["rating"][10,1] < base["rating"][10,0]
    x[10] *= -1
    changed, _ = design(frame,x)
    np.testing.assert_allclose(base["joint"][:12],changed["joint"][:12])
    assert base["rating"][12,0] > changed["rating"][12,0]
    frame.loc[10,["home_team_id","away_team_id"]] = [2,1]
    reverse,_ = design(frame,x)
    np.testing.assert_allclose(reverse["joint"][10],-base["joint"][10],atol=1e-12)
    with pytest.raises(ValueError):
        design(frame.assign(home_team_id=1),x)
