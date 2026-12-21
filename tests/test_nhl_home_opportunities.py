import pandas as pd
import numpy as np
import pytest

from scripts.nhl_home_opportunities import design


def test_power_plays_only_affect_later_predictions():
    frame = pd.DataFrame(dict(year=2026, game_date=pd.date_range("2026-10-01", periods=18),
                              home_team_id=1, away_team_id=2))
    calls = {k:[[3, 2, 1], [5, 3, 1]] for k in frame.index}
    boxes = {k:np.array([[1., 1, 500], [.1, 0, 300]]) for k in frame.index}
    old = design(frame, boxes, calls)
    assert not old[-1][:5].any() and old[-1][5:].all()
    assert old[2][9, 0] > 0
    assert old[0][9, 0] > 0
    calls[9] = [[12, 4, 2], [1, 0, 0]]
    boxes[9] = boxes[9][::-1]
    new = design(frame, boxes, calls)
    for a, b in zip(old[:-1], new[:-1], strict=True):
        np.testing.assert_allclose(a[:10], b[:10])
        assert not np.allclose(a[10:], b[10:])
    frame.loc[10, "game_date"] = frame.loc[9, "game_date"]
    with pytest.raises(ValueError):
        design(frame, boxes, calls)
