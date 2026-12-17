import datetime as dt
import gzip
import json

import pandas as pd
import pytest

from scripts.pregame_trial import analysis, matches, run
from scripts.v4_daily import preserve


def test_only_changes_outside_the_pair_pass(tmp_path):
    row = {"league_id": 4, "home_team_id": 1, "away_team_id": 2, "game_date": "2026-12-18", "game_id": 1}
    prior = {**row, "away_team_id": 3, "game_date": "2026-12-16", "game_id": 2}
    unrelated = {**prior, "home_team_id": 4, "game_id": 3}
    base = [prior, row]
    snapshot = preserve(tmp_path / "schedules", base)
    assert matches(tmp_path, snapshot, [row], base + [unrelated]) == [row]
    assert not matches(tmp_path, snapshot, [row], [row])
    assert not matches(tmp_path, snapshot, [row], [row, {**prior, "home_goal_count": 2}])
    assert not matches(tmp_path, snapshot, [{**row, "away_team_id": 5}], base)
    assert not matches(tmp_path, "../bad", [row], base)
    (tmp_path / "schedules" / f"{snapshot}.json.gz").write_bytes(gzip.compress(b"[]"))
    with pytest.raises(ValueError, match="Invalid original"):
        matches(tmp_path, snapshot, [row], base)


def test_trial_refuses_untrusted_weights(tmp_path):
    study = tmp_path / "pregame-study"
    study.mkdir()
    (study / "nhl-spec.json").write_text(json.dumps({"league": "nhl", "models": {}}))
    with pytest.raises(ValueError, match="Unverified"):
        run(tmp_path, tmp_path, tmp_path, "nhl", dt.date(2026, 12, 18), [], pd.DataFrame(), [], "0")


def test_settled_analysis_keeps_close_denominator_fixed():
    rows = [
        {"home_win": 1, "probabilities": {"v4": 0.49, "players": 0.6}},
        {"home_win": 0, "probabilities": {"v4": 0.70, "players": 0.49}},
    ]
    r = analysis(rows, ["players"])
    assert r["close_games"] == 1 and r["close_correct"] == {"v4": 0, "players": 1}
    assert r["confidence"]["players"]["selected"][1]["correct"] == 1
    assert r["confidence"]["v4"]["selected"][1]["correct"] == 0
