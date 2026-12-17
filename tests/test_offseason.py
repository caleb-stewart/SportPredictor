import copy
import json

import numpy as np
import pandas as pd
import pytest

from scripts.offseason_replay import rosters as load_rosters
from scripts.offseason_replay import validate_games
from services.hockey_v4 import features
from services.offseason import adjust_home, checked_roster, replay_ratings, returning_share


def schedule():
    dates = [pd.Timestamp(2025, 3, i) for i in range(1, 9)] + [pd.Timestamp(2025, 10, i) for i in range(1, 7)]
    return pd.DataFrame(
        [
            {
                "game_id": i,
                "game_date": day,
                "year": 2024 if i < 8 else 2025,
                "home_team_id": 1,
                "away_team_id": 2,
                "home_win": 1,
                "home_goal_count": 4,
                "away_goal_count": 2,
                "home_shots_on_goal_total": 31,
                "away_shots_on_goal_total": 24,
            }
            for i, day in enumerate(dates)
        ]
    )


def test_carryover_cannot_use_current_roster_or_result():
    games = schedule()
    rosters = {i: {"home": {1, 2} if i < 8 else {1, 3}, "away": {4, 5}} for i in range(len(games))}
    data = replay_ratings(games, rosters)
    expected = features(games, "nhl")
    for col in ("elo", "goals", "shots"):
        np.testing.assert_allclose(data["reference_" + col], expected[col], rtol=0, atol=1e-10)
    assert data.loc[8, "reset_elo"] == 0
    assert data.loc[8, "quarter_elo"] == pytest.approx(data.loc[8, "reference_elo"] / 2)
    assert data.home_share.iloc[:11].isna().all()
    assert data.loc[11, "home_share"] == 0.5 and data.loc[11, "away_share"] == 1
    assert data.loc[11, "turnover_elo"] != data.loc[11, "reference_elo"]
    changed = copy.deepcopy(rosters)
    changed[10]["home"] = {1, 2}
    games.loc[10, ["home_win", "home_goal_count"]] = [0, 1]
    other = replay_ratings(games, changed)
    pd.testing.assert_frame_equal(data.iloc[:11], other.iloc[:11])
    assert other.loc[11, "home_share"] > data.loc[11, "home_share"]
    assert other.loc[13, "home_share"] == other.loc[11, "home_share"]


def test_missing_coverage_is_not_zero_retention():
    assert returning_share([{1}] * 5 + [None] * 3, [{3}] * 3) is None
    assert returning_share([{1}] * 8, [{3}, None, None]) is None
    assert returning_share([{1}] * 6 + [None] * 2, [{3}, {3}, None]) == 0
    data = replay_ratings(schedule(), {})
    np.testing.assert_array_equal(data.turnover_goals, data.reference_goals)
    np.testing.assert_array_equal(data.relative_elo, data.reference_elo)


def test_home_drift_only_uses_prior_dates_in_window():
    f = pd.DataFrame(
        {
            "game_date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2025-02-01"]),
            "home_win": [1, 1, 0, 0],
            "p": [0.5] * 4,
        }
    )
    pred = adjust_home(f, "p")
    assert pred[0] == pred[1] == pred[3] == 0.5
    assert pred[2] > 0.5
    f.loc[2, "home_win"] = 1
    pd.testing.assert_series_equal(pred, adjust_home(f, "p"))


def sample_box():
    games = schedule()
    validate_games(games)
    box = {"game_date": "2025-03-01", "game_id": 0, "league": "whl"}
    for key, n in [("home", 1), ("away", 2)]:
        box[key] = {
            "id": n,
            "skaters": [
                {"id": n * 100 + i, "goals": int(i < (4 if n == 1 else 2)), "assists": 0} for i in range(18)
            ],
            "goalies": [{"id": n * 100 + 30, "starter": True, "shots": 20, "saves": 18}],
        }
    return box


def test_box_mismatch_and_ambiguous_date_are_rejected():
    games = schedule()
    g = next(games.itertuples())
    box = sample_box()
    assert checked_roster(g, box, "whl")[1] == "valid"
    assert checked_roster(g, box, "nhl")[1] == "league"
    box["home"]["goalies"][0]["shots"] = 30
    assert checked_roster(g, box, "whl")[1] == "shots"
    box["home"]["goalies"][0]["shots"] = 20
    box["away"]["skaters"][0]["goals"] = 0
    assert checked_roster(g, box, "whl")[1] == "goals"
    games.loc[1, "game_date"] = games.loc[0, "game_date"]
    with pytest.raises(ValueError, match="same-day"):
        replay_ratings(games, {})


def test_pilot_ignores_later_imports_but_detects_modified_sources(tmp_path):
    games = schedule()
    root = tmp_path / "daily/20261214/history/whl"
    root.mkdir(parents=True)
    box = sample_box()
    for side in ("home", "away"):
        for p in box[side]["skaters"]:
            p["name"] = "Andy García"
    first = root / "0.json"
    first.write_text(json.dumps(box))
    pilot = load_rosters(tmp_path, "whl", games)
    box.update(game_id=1, game_date="2025-03-02")
    box["home"]["skaters"][0]["name"] = "Andy Smith"
    (root / "1.json").write_text(json.dumps(box))
    assert load_rosters(tmp_path, "whl", games, pilot[2]) == pilot
    _, audit, _ = load_rosters(tmp_path, "whl", games)
    assert audit["identity"] == {"skater_ids": 36, "surname_flags": 1, "same_day_flags": 0}
    first.write_text(first.read_text() + "\n")
    with pytest.raises(ValueError, match="snapshot changed"):
        load_rosters(tmp_path, "whl", games, pilot[2])
