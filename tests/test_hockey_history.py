import numpy as np
import pandas as pd
import pytest

from scripts.compare_hockey_history import clean_games, paired_interval, rating_rows, stack_rows
from scripts.hockey_history_data import COLUMNS, summary_games, supplement_whl
from services.training_features import FEATURE_COLUMNS


def finals():
    return pd.DataFrame(
        [
            [1, i, date, 289, 1, 2, 3, 1, 32, 20, 0.125, 0.25, 0.6, 0.4]
            for i, date in enumerate(pd.date_range("2025-10-01", periods=17))
        ],
        columns=COLUMNS,
    )


def test_features_are_strictly_prior_and_current_result_updates_next_game():
    raw = finals()
    initial = clean_games(raw)
    raw.loc[15, ["home_goal_count", "home_shots_on_goal_total"]] = [0, 10]
    changed = clean_games(raw)
    before, after = rating_rows(initial), rating_rows(changed)
    np.testing.assert_array_equal(before[:16], after[:16])
    assert not np.array_equal(before[16], after[16])
    a, b = stack_rows(initial), stack_rows(changed)
    np.testing.assert_array_equal(
        a.loc[a.game_id == 15, FEATURE_COLUMNS], b.loc[b.game_id == 15, FEATURE_COLUMNS]
    )
    assert b.loc[(b.game_id == 16) & (b.k_value == 15), "goals_for_avg_diff"].item() == pytest.approx(1.8)
    assert b[b.k_value == 15].game_id.tolist() == [15, 16]


def test_ambiguous_double_headers_excluded_and_duplicates_fail():
    raw = finals()
    raw.loc[1, "game_date"] = raw.loc[0, "game_date"]
    assert clean_games(raw).game_id.min() == 2
    with pytest.raises(ValueError):
        clean_games(pd.concat([raw, raw]))


def test_shootout_is_a_single_deciding_goal_and_inconsistent_totals_fail():
    game = {
        "gameId": 2017020001,
        "gameDate": "2017-10-05",
        "goalsFor": 2,
        "goalsAgainst": 2,
        "shotsForPerGame": 30,
        "shotsAgainstPerGame": 30,
    }
    home = dict(game, teamId=1, homeRoad="H", wins=0, winsInShootout=0)
    away = dict(game, teamId=2, homeRoad="R", wins=1, winsInShootout=1)
    (result,) = summary_games(2017, [away, home])
    assert (result["home_goal_count"], result["away_goal_count"]) == (2, 3)
    with pytest.raises(ValueError):
        list(summary_games(2017, [home, dict(away, shotsAgainstPerGame=22)]))


def test_supplement_checks_final_scores_and_rounds_new_stats():
    raw = finals()
    addition = raw.iloc[-1].to_dict()
    addition.update(game_id=18, home_power_play_percentage=0.333333)
    out = supplement_whl(raw, [{"game_id": 0, "home_goal_count": 3}, addition])
    assert len(out) == 18 and out.iloc[-1].home_power_play_percentage == 0.3333
    with pytest.raises(ValueError):
        supplement_whl(raw, [{"game_id": 0, "home_goal_count": 4}])


def test_paired_resampling_keeps_identical_predictions_together():
    sample = clean_games(finals())
    sample["a"] = sample["b"] = 0.6
    assert paired_interval(sample, "a", "b") == {"delta": 0, "low": 0, "high": 0}
