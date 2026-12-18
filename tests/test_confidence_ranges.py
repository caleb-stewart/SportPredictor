import pandas as pd
import pytest

from scripts.pregame_dashboard import uncertainty


def test_ranges_compare_groups_within_each_week_and_use_their_own_denominators():
    frame = pd.DataFrame(
        {
            "game_date": pd.date_range("2025-10-01", periods=10, freq="7D").repeat(3),
            "v4": [0.8, 0.6, 0.45] * 10,
            "home_win": [1, 1, 1] * 10,
        },
        index=range(10, 40),
    )
    a, b, c = uncertainty(frame, "v4")
    assert a is None
    assert b["difference_range"] == pytest.approx([1, 1])
    assert b["gap_range"] == pytest.approx([0.3, 0.3])
    assert c["difference_range"] == pytest.approx([0.5, 0.5])
    assert c["gap_range"] == pytest.approx([0.2, 0.2])
    assert uncertainty(frame.iloc[:18], "v4") == [None] * 3
