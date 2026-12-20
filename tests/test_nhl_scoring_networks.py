from collections import Counter

import numpy as np
import pandas as pd
import pytest

from scripts.nhl_scoring_networks import concentration, design, projection, update


def test_same_day_credit_and_roster_cannot_leak_into_prediction():
    frame = pd.DataFrame(dict(year=2026, home_team_id=1, away_team_id=2,
                              game_date=pd.date_range("2026-10-01", periods=16)))
    records = {i: [({1, 2}, [(1, 2, 0)]), ({3, 4}, [(3, 0, 0)])] for i in frame.index}
    a, ready = design(frame, records)
    assert ready.tolist() == [False]*12 + [True]*4
    records[13][0] = ({5, 6}, [(5, 6, 0)]*4)
    b, _ = design(frame, records)
    for key in a:
        np.testing.assert_array_equal(a[key][:14], b[key][:14])
        assert np.any(a[key][14] != b[key][14])
    records[14][0] = ({3, 4}, [])
    with pytest.raises(ValueError, match="twice"):
        design(frame, records)


def test_recurring_partnership_retained_and_player_history_moves():
    state = {}
    update(state, 0, {1, 2}, [(1, 2, 0)]*3)
    prior = [(2026, {1, 2}, [(1, 2, 0)])]*12
    values = projection(prior, state, 1, 2026)
    np.testing.assert_allclose(values[3:6], [1, 1, 11/12])
    assert values[0] > projection(prior, {}, 1, 2026)[0]
    assert projection(prior, {}, 1, 2027) is None
    assert concentration(Counter()) == 0
