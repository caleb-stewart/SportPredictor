import numpy as np
import pandas as pd
import pytest

from scripts.rating_review import checkpoints, metrics, walk
from scripts.train_hockey_v4 import scores


def panel():
    years = np.repeat(range(2015, 2027), 20)
    result = np.tile([1, 0], 120)
    frame = pd.DataFrame(
        {
            "year": years,
            "game_date": pd.to_datetime(years.astype(str) + "-10-01"),
            "home_win": result,
            "v4": 0.55,
            "other": 0.25 + 0.50 * result,
        }
    )
    return frame


def test_matching_scores_and_changed_picks():
    frame = panel()
    ours = metrics(frame, ["v4", "other"])
    expected = scores(frame, ["v4", "other"])
    for k in ours:
        for key in ["games", "correct", "accuracy", "log_loss", "brier"]:
            assert ours[k][key] == pytest.approx(expected[k][key])
    assert ours["other"]["gained"] == 120 and ours["other"]["lost"] == 0
    frame.loc[0, "other"] = np.nan
    with pytest.raises(ValueError):
        metrics(frame, ["other"])


def test_model_choice_ignores_target_year_outcomes():
    frame = panel()
    first = walk(frame, ["v4", "other"])
    assert first["choices"]["2022"] == "other"
    frame.loc[frame.year >= 2022, "other"] = 1 - frame.other
    second = walk(frame, ["v4", "other"])
    assert first["choices"]["2022"] == second["choices"]["2022"]
    assert first["scores"]["walk"]["correct"] > second["scores"]["walk"]["correct"]


def test_checkpoints_count_close_changes_on_all_games_but_compare_only_complete_blocks():
    data = panel()
    data["v4"] = 0.525
    data.loc[0, "v4"] = 0.53
    data.loc[100:199, "other"] = 0.6
    result = checkpoints(data, ["v4", "other"])
    assert result["other"] == {"near": 70, "median": 25.0, "ahead": 1, "tied": 1, "behind": 0}
    assert result["v4"]["tied"] == 2
    data.loc[1, "v4"] = 0.526
    assert checkpoints(data, ["other"])["other"]["near"] == 69
    for bad in (data.iloc[::-1], data[:99], pd.concat([data, data.tail(1)])):
        with pytest.raises(ValueError):
            checkpoints(bad, ["other"])
