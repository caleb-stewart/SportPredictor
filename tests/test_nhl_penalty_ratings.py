import numpy as np
import pandas as pd
import pytest

from scripts.nhl_penalty_ratings import replay
from services.nhl_penalty_ratings import advance, features, initial, season


def test_evening_results_cannot_affect_earlier_or_same_day_games():
    games = pd.DataFrame(dict(game_date=pd.date_range("2024-01-01", periods=15), year=2023,
                              home_team_id=1, away_team_id=2))
    data = {i: [[2, 1, 1], [5, 1, 3]] for i in range(15)}
    _, first, ready = replay(games, data)
    assert not ready[:5].any() and ready[5:].all()
    assert first[5, 0] > 0
    data[11] = [[5, 3, 0], [0, 0, 0]]
    _, second, _ = replay(games, data)
    np.testing.assert_array_equal(first[:12], second[:12])
    assert second[12, 0] < first[12, 0]
    with pytest.raises(ValueError):
        replay(games.iloc[::-1], data)


def test_commit_and_draw_are_opposite_and_carry_over():
    state = initial()
    season(state, 2023)
    advance(state, 1, 2, [[1, 1, 0], [5, 2, 1]])
    a = features(state, 1, 2)[0]
    assert a[4] < 0 < a[5]
    season(state, 2024)
    assert features(state, 1, 2)[0][4] == pytest.approx(a[4] / 2)


def test_live_replay_equal_on_earlier_days_and_skip_unverified():
    from scripts.nhl_penalty_trial import update, predict

    games = pd.DataFrame(dict(game_date=pd.date_range("2026-11-01", periods=12), year=2026,
                              home_team_id=1, away_team_id=2))
    counts = {i: [[2, 1, 1], [5, 1, 3]] for i in range(12)}
    rows = [dict(game_id=i, game_date=str(day.date()), counts=counts[i], home_team_id=1, away_team_id=2,
                 provider_final=True, provider_pending_final=False, verified_stats=(i != 9),
                 home_goal_count=2, away_goal_count=1) for i, day in enumerate(games.game_date)]
    del counts[9]
    _, x, _ = replay(games, counts)
    spec = dict(through="2026-10-31", weights=[.1, -.3, .2, .4, .1, .2], state=initial())
    season(spec["state"], 2026)
    update(spec, rows[::-1], rows[10]["game_date"])
    assert spec["through"] == rows[8]["game_date"]
    assert predict(spec, rows[10], .5) == pytest.approx(1 / (1 + np.exp(-x[10] @ spec["weights"])))
    with pytest.raises(ValueError):
        predict(spec, rows[8], .5)


def test_compaction_skips_missing_period_and_excludes_personal_data():
    import json
    from scripts.nhl_penalty_trial import compact

    row = dict(provider_final=True, provider_pending_final=False, verified_stats=True, home_goal_count=2,
               away_goal_count=1, penalties=[], home_code="TOR", away_code="NJD")
    data = json.loads(compact(json.dumps([row]).encode()))[0]
    assert data["counts"] is None and "penalties" not in data
