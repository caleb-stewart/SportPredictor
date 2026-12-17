import numpy as np
import pandas as pd
import pytest

from scripts.shared_hockey import OPTIONAL, compare, design


def test_separate_league_slopes_are_orthogonal():
    x = pd.DataFrame({"elo": [2.0], "rest": [3.0]})
    local = np.zeros((1, 5))

    def cross(policy):
        return (design(x, local, "nhl", policy) @ design(x, local, "whl", policy).T).item()

    assert cross("separate") == pytest.approx(0)
    assert cross("schedule") == pytest.approx(9)
    assert cross("shared") == pytest.approx(13)
    assert 0 < cross("partial") < cross("shared")


def test_changes_in_either_target_season_are_never_used_for_training():
    rng = np.random.default_rng(17)
    tables = {}
    for league, extra in OPTIONAL.items():
        data = pd.DataFrame(
            {
                "year": np.repeat([2023, 2024], 120),
                "home_win": rng.integers(0, 2, 240),
                "game_date": pd.date_range("2023-09-01", periods=240),
            }
        )
        for col in ["elo", "rest", *extra]:
            data[col] = rng.normal(size=240)
        tables[league] = data
    first = compare(tables, ["elo", "rest"], 2024)
    tables["whl"].loc[120:, "home_win"] = 1
    tables["nhl"].loc[120:, "home_win"] = 0
    second = compare(tables, ["elo", "rest"], 2024)
    for league in tables:
        for k in first[league]:
            np.testing.assert_array_equal(first[league][k], second[league][k])
    tables["whl"].loc[119, "game_date"] = pd.Timestamp("2026-01-01")
    with pytest.raises(ValueError, match="joint training"):
        compare(tables, ["elo", "rest"], 2024)
