import copy
import json

import pytest

from scripts.paired_review import app_capture, checkpoint, review


def samples():
    return [
        {
            "game_id": i,
            "game_date": f"2026-12-{10 + i}",
            "scheduled": f"2026-12-{10 + i}T20:00:00+00:00",
            "home_win": i % 2,
            "probabilities": {"v4": 0.45, "age": 0.7},
            "app": None,
        }
        for i in range(6)
    ]


def test_distinct_frozen_blocks_survive_late_game_and_detect_correction(tmp_path):
    rows = samples()
    first = checkpoint(tmp_path, "whl", "sha", rows[1:4], ["age"], size=3)
    assert first["remaining"] == 3 and first["next_block"] == 2
    second = checkpoint(tmp_path, "whl", "sha", rows, ["age"], size=3)
    assert second["status"] == "ready_for_review"
    files = sorted((tmp_path / "reviews").glob("*.json"))
    ids = [[r["game_id"] for r in json.loads(f.read_text())["games"]] for f in files]
    assert ids == [[1, 2, 3], [0, 4, 5]]
    original = files[0].read_bytes()
    rows[1]["home_win"] = 0
    assert checkpoint(tmp_path, "whl", "sha", rows, ["age"], size=3)["status"] == "recheck_results"
    assert files[0].read_bytes() == original
    with pytest.raises(ValueError, match="Duplicate"):
        checkpoint(tmp_path, "whl", "sha", rows + rows, ["age"], size=3)


def test_split_live_versions_and_respect_real_pick_at_rounded_half(tmp_path):
    rows = samples()
    rows[0]["app"] = {"model_version": "first", "home_pick": False, "probability": 0.50}
    rows[1]["app"] = {"model_version": "next", "home_pick": True, "probability": 0.63}
    info = review(tmp_path, "whl", "sha", rows, ["age"])
    assert info["missing_app"] == 4
    assert info["vs_app"]["first"]["scores"]["app"]["correct"] == 1
    assert info["vs_app"]["first"]["scores"]["age"]["lost"] == 1
    assert info["vs_app"]["next"]["games"] == 1
    assert info["comparison"]["scores"]["age"]["disagreements"] == 6
    rows[2]["probabilities"]["age"] = float("nan")
    with pytest.raises(ValueError, match="probabilities"):
        review(tmp_path, "whl", "sha", rows, ["age"])


def test_app_must_be_captured_before_the_original_start(tmp_path):
    row = {
        "game_id": 1,
        "home_team_id": 22,
        "away_team_id": 88,
        "model_version": "first",
        "home_pick": True,
        "probability": 0.7,
        "scheduled": "2026-12-11T20:00:00+00:00",
        "predicted": "2026-12-11T18:00:00+00:00",
        "observed": "2026-12-11T19:00:00+00:00",
    }
    game = {**row, "scheduled_time_utc": row["scheduled"]}
    path = tmp_path / "app.json"
    path.write_text(json.dumps(row))
    assert app_capture(path, game) == row
    late = copy.deepcopy(row)
    late["observed"] = row["scheduled"]
    path.write_text(json.dumps(late))
    assert app_capture(path, game) is None
