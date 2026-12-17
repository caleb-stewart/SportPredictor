import numpy as np
import pandas as pd
import pytest

from scripts.confidence_audit import audit


def test_pregame_calibration_uses_only_prior_dates_and_resets():
    data = pd.DataFrame(
        {
            "game_id": [1, 2, 3, 4, 5],
            "year": [2025] * 4 + [2026],
            "game_date": pd.to_datetime(
                ["2025-10-01", "2025-10-01", "2025-10-02", "2025-10-03", "2026-10-02"]
            ),
            "p": [0.78] * 5,
            "home_win": [0, 0, 0, 1, 1],
        }
    )
    base = audit(data)
    np.testing.assert_allclose(base.adjusted.iloc[[0, 1, 4]], 0.78)
    assert base.adjusted.iloc[2] < 0.78
    data.loc[2, "home_win"] = 1
    changed = audit(data.iloc[::-1])
    np.testing.assert_allclose(base.adjusted[:3], changed.adjusted[:3])
    assert changed.adjusted.iloc[3] > base.adjusted.iloc[3]
    with pytest.raises(ValueError):
        audit(pd.concat([data, data]))
