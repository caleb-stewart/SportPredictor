import gzip
import json

import pandas as pd
import pytest

from scripts.export_final_replays import checked, publish, recent_predictions


def test_export_is_repeatable_and_rejects_lost_history(tmp_path):
    path = tmp_path / "replay.json.gz"
    previous = {"whl": {"1": {}}, "nhl": {"2": {}}}
    publish(path, previous)
    original = path.stat().st_ino
    publish(path, previous)
    assert path.stat().st_ino == original
    with pytest.raises(ValueError, match="shrink"):
        publish(path, {**previous, "nhl": {}})
    publish(path, {**previous, "nhl": {"2": {}, "3": {}}})
    archived, = (tmp_path / "archive").iterdir()
    assert json.loads(gzip.decompress(archived.read_bytes())) == previous


def test_bad_source_and_training_overlap_are_rejected():
    with pytest.raises(ValueError, match="SHA-256"):
        checked(b"wrong", "0" * 64)
    for day in ("2026-12-14", "2027-10-13"):
        frame = pd.DataFrame({"game_date": [pd.Timestamp(day)], "year": [int(day[:4])]})
        with pytest.raises(ValueError, match="outside"):
            recent_predictions({"league": "whl", "challenger": "combined"}, frame, None)


def test_current_and_future_outcomes_cannot_change_first_replay():
    import numpy as np

    class Rating:
        def predict_proba(self, frame):
            p = 1 / (1 + np.exp(-frame.iloc[:, 0].to_numpy()))
            return np.stack((1 - p, p), axis=1)

    from services.hockey_v4 import BASE
    games = pd.DataFrame({
        "game_date": pd.to_datetime(["2026-12-15", "2026-12-16"]),
        "year": [2026, 2026], "game_id": [1, 2], "home_team_id": [11, 11], "away_team_id": [12, 12],
        "home_goal_count": [1, 1], "away_goal_count": [0, 0], "home_win": [1, 1],
        **{side + "_" + col: [value, value] for side in ("home", "away") for col, value in (
            ("shots_on_goal_total", 20), ("power_play_percentage", .1), ("faceoff_win_percentage", .5)
        )},
    })
    bundle = dict(league="whl", challenger="combined", games=games.iloc[:0],
                  models={"combined": Rating()}, columns={"combined": BASE}, quality={}, goalies={})
    a = recent_predictions(bundle, games, None)
    b = recent_predictions(bundle, games.assign(home_win=0, home_goal_count=0, away_goal_count=3), None)
    assert a.loc[1, "probability"] == b.loc[1, "probability"]
    assert a.loc[2, "probability"] != b.loc[2, "probability"]
