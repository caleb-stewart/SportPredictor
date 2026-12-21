import numpy as np
import pytest

from scripts.nhl_roster_opportunities import matrix


def test_home_penalty_updates_away_production_and_full_volume():
    common = (np.ones((1, 2, 4)), np.zeros((1, 4)), np.array([[[.24, .2], [.12, .18]]]), np.array([.6]))
    original = matrix(*common, np.zeros((1, 2)))
    extra = np.array([[1., 0.]])
    full = matrix(*common, extra)
    goals = matrix(*common, extra, goals_only=True)
    np.testing.assert_allclose(full[0, :6], [1., 0., 0., 0., .12, .02])
    assert full[0, 6] > 0
    np.testing.assert_allclose((full-original)[0, -2:], [-.12, -.18])
    np.testing.assert_allclose(full[:, -2:], goals[:, -2:])
    np.testing.assert_array_equal(goals[:, :-2], original[:, :-2])
    with pytest.raises(ValueError):
        matrix(*common, -2*extra)
