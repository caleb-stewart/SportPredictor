import numpy as np
import pandas as pd

from scripts.nhl_latent_strength import Filter, design


def test_defense_and_attack_learn_and_uncertainty_shrinks():
    model = Filter(4, .09, .0004)
    before = model.cov.copy()
    model.observe(np.array([0]), np.array([3]), np.array([1.]), np.array([1.]))
    assert model.mean[0] > 0 and model.mean[3] == -model.mean[0]
    assert model.cov[0, 0] < before[0, 0]
    assert np.linalg.eigvalsh(model.cov).min() > 0
    value = model.mean[0]
    model.reset()
    assert model.mean[0] == .5*value and model.cov[0, 0] < before[0, 0]


def test_only_preceding_dates_enter_matchups():
    frame = pd.DataFrame(dict(game_date=pd.date_range("2025-10-01", periods=7).repeat(2),
                              year=2025, home_team_id=[1, 3]*7, away_team_id=[2, 4]*7))
    history = pd.DataFrame(np.ones((14, 6)), columns=pd.MultiIndex.from_product(
        [["quality", "residual", "variance"], [1, 0]]))
    a, _, ready = design(frame, history, .0004)
    assert ready.tolist() == [False]*10+[True]*4
    history.loc[10, ("quality", 1)] = 4
    b, _, _ = design(frame, history, .0004)
    np.testing.assert_array_equal(a[:12], b[:12])
    np.testing.assert_array_equal(a[:, 1], b[:, 1])
    assert np.any(a[12:, 0] != b[12:, 0])
