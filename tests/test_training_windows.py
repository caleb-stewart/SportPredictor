import numpy as np
import pandas as pd
import pytest

from scripts.training_windows import WINDOWS, predict, window


def sample():
    return pd.DataFrame(
        [
            {"year": y, "game_date": pd.Timestamp(y, 10, 1), "x": i, "home_win": (i + y) % 2}
            for y in range(2016, 2026)
            for i in range(5)
        ]
    )


def test_weights_and_training_boundaries():
    train = sample().query("year < 2025")
    for name in WINDOWS:
        rows, weights = window(train, 2025, name)
        assert len(rows) == {"three": 15, "six": 30}.get(name, len(train))
        assert weights.sum() == pytest.approx(len(train))
        if name == "decay":
            assert weights[-1] == pytest.approx(2 * weights[-16])
        else:
            assert np.all(weights == weights[0])
    with pytest.raises(ValueError, match="Invalid training"):
        window(train, 2024, "six")
    with pytest.raises(ValueError, match="Missing"):
        window(train[train.year != 2023], 2025, "three")


def test_fixed_features_ignore_target_results():
    rows = sample()
    first = predict(rows, ["x"], [2024], 1.0)
    rows.loc[rows.year >= 2024, "home_win"] = 0
    second = predict(rows, ["x"], [2024], 1.0)
    pd.testing.assert_frame_equal(first[list(WINDOWS)], second[list(WINDOWS)])
    rows.loc[0, "game_date"] = pd.Timestamp("2024-10-01")
    with pytest.raises(ValueError, match="season boundary"):
        predict(rows, ["x"], [2024], 1.0)
