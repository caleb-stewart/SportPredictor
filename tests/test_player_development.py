import copy
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from scripts.development_trial import SPEC, evaluate, original_matches, project
from scripts.shadow_hockey_v4 import first_write
from services.player_development import (
    event_rates,
    growth,
    learn_recent,
    newcomer_rate,
    omissions,
    opposing_context,
    rolling,
)


def test_age_projection_uses_only_prior_transitions():
    seasons = {
        y: {
            k: {"born": 2005 - k % 3, "goals": (k % 6) * (y - 2020), "assists": 0, "gp": 50}
            for k in range(150)
        }
        for y in [2021, 2022, 2023, 2024]
    }
    seasons[2022][160] = {"born": 2006, "goals": 4, "assists": 0, "gp": 25}
    predictions, n = growth(seasons, 2023, "whl")
    assert n == 150 and len(predictions) == 151
    before = newcomer_rate(seasons, 2023)
    seasons[2023][2]["goals"] = 40
    seasons[2024].clear()
    assert growth(seasons, 2023, "whl") == (predictions, n)
    assert newcomer_rate(seasons, 2023) == before
    assert growth(seasons, 2022, "whl") == ({}, 0)


def test_opponent_and_defense_adjustments():
    # Identical production against teams that usually allow one vs five goals.
    prior = {
        1: [(3, 2, 20, True, {10: 1}), (4, 2, 40, True, {11: 1})] * 10,
        2: [(3, 1, 30, True, {20: 1}), (4, 5, 30, True, {20: 1})] * 10,
    }
    attack, defense = opposing_context(prior, {20})
    assert attack[10] > 0 > attack[11]
    assert defense[10] > 0 > defense[11]
    assert 20 not in defense and 20 not in attack
    assert omissions(
        prior, {10: {"gp": 10, "goals": 10, "assists": 0}, 11: {"gp": 9, "goals": 10, "assists": 0}}
    ) == {11, 20}
    events = event_rates(
        {1: {"gp": 10, "blocks": 10, "takeaways": 1}, 2: {"gp": 10, "blocks": 2, "takeaways": 0}}
    )
    assert events[1] > 0 > events[2]


def schedule():
    return pd.DataFrame(
        {
            "game_id": range(1, 7),
            "game_date": pd.date_range("2026-10-01", periods=6),
            "home_team_id": 1,
            "away_team_id": 2,
        }
    )


def test_recent_lineup_does_not_read_current_appearances_or_points():
    games = schedule()
    boxes = {i: {"home": {1: 1, 3: 0}, "away": {2: 1, 4: 0}} for i in range(1, 7)}

    def run(data):
        return rolling(games, data, {1: (0.1, 0.2)}, [], ({}, {}, {}), 0.1)

    original = run(boxes)
    assert set(original["usable"]) == {4, 5, 6}
    assert original["age_prior"][4] > original["plain_prior"][4]
    changed = copy.deepcopy(boxes)
    changed[4]["home"] = {5: 3, 6: 0}
    other = run(changed)
    assert original["age_prior"][4] == other["age_prior"][4]
    assert original["age_prior"][5] != other["age_prior"][5]
    assert not run({})["usable"]
    with pytest.raises(ValueError, match="cutoff"):
        project(games, games.iloc[-1:], {}, {})


def test_training_data_must_precede_target_season():
    f = pd.DataFrame(
        {
            "v4": 0.5,
            "usable": True,
            "year": [2024] * 400 + [2025] * 2,
            "game_date": pd.date_range("2024-01-01", periods=402),
            "edge": [-0.5, 0.5] * 201,
            "home_win": [0, 1] * 201,
        }
    )
    pred, detail = learn_recent(f, ["edge"])
    assert detail["2025"]["train"] == 400
    assert pred.iloc[:400].eq(0.5).all()
    assert pred.iloc[400] < 0.5 < pred.iloc[401]
    f.loc[400:, "home_win"] = [1, 0]
    np.testing.assert_array_equal(pred, learn_recent(f, ["edge"])[0])
    f.loc[401, "game_date"] = f.game_date.min()
    with pytest.raises(ValueError, match="crossed target season"):
        learn_recent(f, ["edge"])


def test_development_ledger_is_immutable_and_checks_start_time(tmp_path):
    folder = tmp_path / "development-trial"
    dest = tmp_path / "shadow"
    folder.mkdir()
    dest.mkdir()
    original = {
        "league": "whl",
        "game_id": 9,
        "home_team_id": 1,
        "away_team_id": 2,
        "issued": "2026-12-19T14:00:00+00:00",
        "scheduled": "2026-12-20T01:00:00+00:00",
        "training_through": "2026-12-14",
        "features_through": "2026-12-18",
        "game_date": "2026-12-19",
        "model_sha256": "xyz",
        "challenger": "combined",
        "home_probability": {"combined": 0.48},
    }
    g = {
        "league_id": 1,
        "game_id": 9,
        "home_team_id": 1,
        "away_team_id": 2,
        "scheduled_time_utc": original["scheduled"],
        "game_date": original["game_date"],
        "provider_final": True,
        "provider_pending_final": False,
        "home_goal_count": 4,
        "away_goal_count": 3,
    }
    spec = {"league": "whl", "through": "2026-12-14", "v4": "xyz"}
    fixture = {**g, "game_date": pd.Timestamp(g["game_date"])}
    assert original_matches(original, fixture, spec, dt.datetime.fromisoformat(original["issued"]))
    assert not original_matches(original, fixture, spec, dt.datetime.fromisoformat(original["scheduled"]))
    pick = {
        **original,
        "spec": SPEC["whl"],
        "original_issued": original["issued"],
        "issued": "2026-12-19T14:01:00+00:00",
        "probabilities": {"v4": 0.48, "age": 0.55, "plain": 0.54},
    }
    path = folder / "whl-9.json"
    first_write(dest / path.name, original)
    assert first_write(path, pick)
    assert not first_write(path, {})
    assert json.loads(path.read_text()) == pick
    report = evaluate(tmp_path, dest, "whl", [g])
    assert report["settled"] == 1 and report["comparison"]["scores"]["age"]["gained"] == 1
    g["scheduled_time_utc"] = "2026-12-20T02:00:00+00:00"
    assert evaluate(tmp_path, dest, "whl", [g])["excluded"] == 1
