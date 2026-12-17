import numpy as np
import pandas as pd
import pytest

from scripts.rating_review import metrics, walk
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
