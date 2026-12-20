import numpy as np
import pandas as pd
import pytest

from scripts.nhl_shift_match import SKATERS, match
from scripts.nhl_shift_impact import projections, solve


def test_match_precedes_substitution_and_requires_goalie_and_shooter():
    def group(ix):
        return ", ".join(str(8000000+i) for i in ix)
    changes = [(0, 0, group(range(6)), "0"), (0, 1, group(range(6, 12)), "0"),
               (45, 0, "8000012", "8000001")]
    attempts = [(45, 0, 8000001, 8000006, "same second"),
                (46, 0, 8000001, 8000006, "gone"), (47, 0, 8000012, 8000006, "new"),
                (48, 0, 8000012, 8000007, "not goalie"), (49, 1, 8000012, 8000000, "other team")]
    rows = list(match(changes, attempts, {8000000, 8000006}))
    assert [r[0] for r in rows] == ["same second", "new"]
    assert len(rows[0]) == 11 and 8000001 in rows[0] and 8000001 not in rows[1]
    assert not list(match(changes, attempts, {8000000}))


def sample():
    dates = pd.date_range("2022-01-26", periods=40, freq="D")
    frame = pd.DataFrame(dict(game_date=dates, home_team_id=1, away_team_id=2, year=2021))
    shots = pd.DataFrame(dict(game_id=frame.index, sign=1, margin=0, sequence=0, period=1, xg=.1, goal=0))
    for i, key in enumerate(SKATERS):
        shots[key] = 8000000+i
    shots.loc[::2, "h0"] = 8000010
    shots.loc[::2, "sign"] = -1
    return frame, shots


def test_projection_never_sees_today_or_future_shot_data():
    frame, shots = sample()
    a, eligible = projections(frame, shots)
    assert not eligible[:5].any() and eligible[5:].all()
    shots.loc[8:, "h0"] = 8000019
    shots.loc[8:, "sign"] = -1
    b, _ = projections(frame, shots)
    for name in a:
        np.testing.assert_allclose(a[name][:9], b[name][:9], atol=1e-12)
    assert not np.allclose(a["joint"][9:], b["joint"][9:])
    shots.loc[0, "a0"] = shots.loc[0, "h0"]
    with pytest.raises(ValueError):
        projections(frame, shots)


def test_monthly_ridge_solver_matches_dense():
    from scipy.sparse import csr_matrix
    x = np.array([[1., -1, 2.], [-1., 1., 0]])
    y = np.array([[.2, .4], [-1., -.6]])
    gram = x.T@x
    penalty = np.array([25., 25., 1.])
    np.testing.assert_allclose(solve(csr_matrix(gram), x.T@y, penalty),
                               np.linalg.solve(gram+np.diag(penalty), x.T@y))


def test_pair_attribution_and_earlier_only_history():
    from scripts.nhl_pair_continuity import aggregate, design
    frame, shots = sample()
    shots.loc[::2, [f"h{i}" for i in range(5)]] = np.array([8000001, 8000002, 8000003, 8000004, 8000010])
    other = shots.assign(sequence=1, sign=-shots.sign)
    other["h4"] = 8000013
    shots = pd.concat([shots, other], ignore_index=True)
    freq, values = aggregate(frame, shots)
    assert (np.asarray(freq.sum(axis=1)) == 20).all()
    np.testing.assert_allclose(values.sum(axis=0), np.zeros(3), atol=1e-10)
    results, ready, count = design(frame, shots)
    assert count > 20 and not ready[:5].any() and ready[5:].all()
    shots.loc[shots.game_id.ge(12), "h4"] = 8000015
    changed, _, _ = design(frame, shots)
    np.testing.assert_allclose(results["combined"][:13], changed["combined"][:13], atol=1e-10)
    assert not np.allclose(results["combined"][13:], changed["combined"][13:])
