import copy

import numpy as np
import pandas as pd
import pytest

from scripts.player_replay import evaluate
from services.player_strength import SIGNALS, reconstruct


def data():
    rows = []
    boxes = {}
    for gid in range(1, 11):
        date = pd.Timestamp(2025, 11, gid)
        rows.append(
            {
                "game_date": date,
                "game_id": gid,
                "year": 2025,
                "home_team_id": 11,
                "away_team_id": 22,
                "home_shots_on_goal_total": 35,
                "away_shots_on_goal_total": 20,
            }
        )
        box = {"game_id": gid, "game_date": str(date.date())}
        for s, team in [("home", 11), ("away", 22)]:
            box[s] = {
                "id": team,
                "skaters": [
                    {"id": team * 100 + i, "goals": int(i == 1 and team == 11), "assists": 0}
                    for i in range(18)
                ],
                "goalies": [{"id": team * 100 + 20, "starter": True, "shots": 25, "saves": 24}],
            }
        boxes[gid] = box
    return pd.DataFrame(rows), boxes


def test_target_points_and_saves_never_price_target_player():
    games, boxes = data()
    boxes[9]["home"]["skaters"][1]["id"] = 999
    boxes[9]["home"]["goalies"][0]["id"] = 998
    before, coverage, _ = reconstruct(games, boxes)
    assert coverage == {"usable": 10} and before.index.tolist() == [9, 10]
    assert before.loc[9, "attack"] < 0 and before.loc[9, "net"] < 0
    changed = copy.deepcopy(boxes)
    changed[9]["home"]["skaters"][1]["goals"] = 5
    changed[9]["home"]["goalies"][0]["saves"] = 2
    after, _, _ = reconstruct(games, changed)
    pd.testing.assert_series_equal(before.loc[9], after.loc[9])
    assert not before.loc[10].equals(after.loc[10])


def test_partial_or_duplicate_player_box_does_not_count_as_history():
    games, boxes = data()
    boxes[4]["home"]["skaters"][2]["id"] = boxes[4]["home"]["skaters"][1]["id"]
    del boxes[3]
    features, coverage, _ = reconstruct(games, boxes)
    assert features.empty and coverage == {"usable": 8, "invalid": 1, "missing": 1}
    with pytest.raises(ValueError):
        reconstruct(games.iloc[::-1], boxes)


def test_offset_fit_never_uses_the_evaluation_labels():
    rng = np.random.default_rng(12)
    frame = pd.DataFrame(rng.normal(size=(700, 3)), columns=SIGNALS)
    frame["game_date"] = pd.date_range("2023-09-01", periods=700)
    frame["year"] = np.repeat([2023, 2024, 2025], [250, 250, 200])
    frame["home_win"] = rng.integers(0, 2, size=700)
    frame["v4"] = 0.55
    first = evaluate(frame)
    frame.loc[frame.year == 2025, "home_win"] = 1 - frame.loc[frame.year == 2025, "home_win"]
    second = evaluate(frame)
    assert first["fitted"]["weights"] == second["fitted"]["weights"]
    assert first["fitted"]["train"] == 500
    assert "fitted" not in evaluate(frame[frame.year == 2025])
