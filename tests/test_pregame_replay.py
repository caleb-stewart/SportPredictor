import copy

import numpy as np
import pandas as pd
import pytest

from scripts.pregame_replay import confidence, replay
from services.pregame_models import plans, predict, tier
from services.pregame_strength import projections
from tests.test_player_strength import data


def example():
    games, boxes = data()
    games["home_goal_count"] = 1
    games["away_goal_count"] = 0
    games["away_shots_on_goal_total"] = 30
    for b in boxes.values():
        b["league"] = "nhl"
    return games, boxes


def test_projection_reproduces_before_start_and_excludes_target():
    games, boxes = example()
    a = projections(games, boxes, "nhl")
    assert not a.loc[5, "usable"] and a.loc[6, "usable"]
    assert a.loc[6, "production"] > 0
    changed = copy.deepcopy(boxes)
    changed[8]["home"]["goalies"][0]["saves"] = 2
    b = projections(games, changed, "nhl")
    pd.testing.assert_frame_equal(a.loc[:8], b.loc[:8])
    assert a.loc[9, "rotation_saves"] > b.loc[9, "rotation_saves"]
    test = projections(games[:7], boxes, "nhl", games.iloc[7:8])
    pd.testing.assert_frame_equal(a.loc[[8]], test)
    with pytest.raises(ValueError):
        projections(games, boxes, "nhl", games.tail(1))


def test_gaps_and_new_season_fall_back():
    games, boxes = example()
    del boxes[2]
    games.loc[9, "year"] = 2026
    games.loc[9, "game_date"] = pd.Timestamp("2026-11-10")
    a = projections(games, boxes, "nhl")
    assert not a.loc[6, "usable"] and a.loc[7, "usable"] and not a.loc[10, "usable"]
    models = {"close_full": {"weights": {}, "intercept": 1}}
    for p in [0.44, 0.56]:
        assert predict(p, {"usable": True}, models)["close_full"] == p
    for p in [0.45, 0.55]:
        assert predict(p, {"usable": True}, models)["close_full"] > p
        assert predict(p, {"usable": False}, models)["close_full"] == p


def test_confidence_counts_selected_and_skipped_and_boundary_ties():
    p = [0.5, 0.45, 0.4, 0.7, 0.72]
    frame = pd.DataFrame({"v4": p, "home_win": [1, 0, 1, 0, 1]})
    c = confidence(frame, "v4")
    assert [tier(x) for x in p] == ["even", "slight", "moderate", "strong", "strong"]
    assert [a["games"] for a in c["bands"]] == [1, 1, 1, 2]
    for a, b in zip(c["selected"], c["skipped"], strict=True):
        assert a["correct"] + b["correct"] == c["all"]["correct"] == 3
        assert a["games"] + b["games"] == 5
    assert c["selected"][1]["games"] == 3
    with pytest.raises(ValueError):
        tier(float("nan"))


def test_forecast_fit_never_uses_later_results():
    rng = np.random.default_rng(12)
    columns = plans("nhl")["all_inputs"]
    frame = pd.DataFrame(rng.normal(size=(300, len(columns))), columns=columns)
    frame["usable"] = True
    frame["game_date"] = pd.date_range("2024-01-01", periods=300)
    frame["year"] = np.repeat([2024, 2025, 2026], [250, 25, 25])
    frame["v4"] = 0.51
    frame["home_win"] = rng.integers(0, 2, len(frame))
    first, fits = replay(frame, "nhl")
    frame.loc[frame.year >= 2025, "home_win"] = 1 - frame.loc[frame.year >= 2025, "home_win"]
    second, other = replay(frame, "nhl")
    assert fits["2025"] == other["2025"]
    assert np.allclose(first.players.iloc[:25], second.players.iloc[:25])
    assert fits["2026"] != other["2026"]
