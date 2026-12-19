import datetime as dt

import numpy as np
import pandas as pd
import pytest

from scripts.preview_hockey import eligible, aligned
from services.online_hockey import MEMBERS, chronological, likelihood_state, likelihood_weights


def games():
    return pd.DataFrame({
        "game_date": pd.to_datetime(["2024-10-01", "2024-10-01", "2024-10-02", "2025-03-02"]),
        "home_win": [1, 0, 1, 0], "home_team_id": [1, 2, 1, 3], "away_team_id": [3, 4, 2, 4],
        **{m: np.array([.45, .32, .43, .47]) + i * .065 for i, m in enumerate(MEMBERS)},
    })


def test_no_same_day_or_future_leakage():
    g = games()
    predicted = chronological(g)
    for date in g.game_date.unique():
        changed = g.copy()
        changed.loc[g.game_date >= date, "home_win"] = 1 - changed.loc[g.game_date >= date, "home_win"]
        pd.testing.assert_frame_equal(predicted[g.game_date <= date], chronological(changed)[g.game_date <= date])
    swapped = chronological(g.iloc[[1, 0, 2, 3]])
    pd.testing.assert_frame_equal(predicted, swapped.sort_index())


def test_private_weight_update_matches_historical_predictions():
    frame = games()
    predictions = chronological(frame)
    state = likelihood_state(frame.iloc[:2])
    for i in (2, 3):
        weights = likelihood_weights(state, frame.game_date[i])
        assert predictions.likelihood[i] == pytest.approx(frame[MEMBERS].iloc[i] @ weights)
        state = likelihood_state(frame.iloc[i:i+1], state)
    with pytest.raises(ValueError):
        likelihood_weights(state, frame.game_date.iloc[-1])
    with pytest.raises(ValueError):
        likelihood_state(frame, state)
    with pytest.raises(ValueError):
        chronological(frame.assign(v4=1.1))


def test_preview_requires_unchanged_future_fixture_and_prior_results():
    now = dt.datetime(2026, 12, 18, 1, tzinfo=dt.UTC)
    row = dict(league_id=4, game_date="2026-12-18", scheduled_time_utc="2026-12-19T01:00:00+00:00",
               game_id=1, home_team_id=1, away_team_id=2, provider_final=False, provider_pending_final=False,
               home_goal_count=None, away_goal_count=None)
    assert eligible([row], "nhl", now)
    assert not eligible([row], "whl", now)
    assert not eligible([row], "nhl", now + dt.timedelta(days=1))
    assert not eligible([dict(row, home_goal_count=0)], "nhl", now)
    assert not eligible([row, dict(row, game_id=2, game_date="2026-12-17")], "nhl", now)
    receipt = dict(row, issued=now.isoformat(), features_through="2026-12-17")
    assert aligned(receipt, row)
    assert not aligned(receipt, dict(row, home_team_id=3))
    assert not aligned(receipt, dict(row, scheduled_time_utc="2026-12-19T02:00:00+00:00"))


def test_only_matching_prestart_comparisons_are_graded(tmp_path):
    import json
    from scripts.preview_hockey import review, SPEC, TRUSTED
    game = dict(league_id=4, game_date="2026-12-18", game_id=9,
                home_team_id=1, away_team_id=2, scheduled_time_utc="2026-12-19T01:00:00+00:00",
                provider_final=True, provider_pending_final=False, home_goal_count=3, away_goal_count=2)
    receipt = dict(game, issued="2026-12-19T00:00:00+00:00", features_through="2026-12-17",
                   model=TRUSTED["nhl"], spec=SPEC, probabilities={"v4": .4, "likelihood": .6})
    path = tmp_path / "nhl-9.json"
    path.write_text(json.dumps(receipt))
    stats = review(tmp_path, [game])
    assert stats["games"] == stats["changed"] == stats["likelihood"] == 1
    assert stats["v4"] == 0 and stats["brier"]["likelihood"] == pytest.approx(.16)
    assert review(tmp_path, [dict(game, provider_pending_final=True)])["games"] == 0
    for changes in (dict(home_team_id=5), dict(issued=game["scheduled_time_utc"]),
                    dict(model="other"), dict(probabilities={"v4": .4})):
        path.write_text(json.dumps({**receipt, **changes}))
        assert review(tmp_path, [game])["games"] == 0


def test_adaptive_backfill_uses_live_weights_and_earlier_dates_only():
    from scripts.release_nhl import update_probabilities
    g = games()
    initial = likelihood_state(g.iloc[:2])
    result = update_probabilities(g.iloc[2:], initial)
    np.testing.assert_allclose(result, chronological(g).likelihood.iloc[2:], atol=1e-14)
    changed = g.copy()
    changed.loc[2:, "home_win"] = 1 - changed.loc[2:, "home_win"]
    assert update_probabilities(changed.iloc[2:], initial).iloc[0] == result.iloc[0]


def test_export_only_aligned_pregame_probabilities(tmp_path):
    import json
    from scripts.preview_hockey import SPEC, TRUSTED
    from scripts.release_nhl import first_picks
    game = dict(league_id=4, game_id=99, home_team_id=10, away_team_id=15,
                scheduled_time_utc="2026-12-19T02:00:00+00:00", game_date="2026-12-18")
    pick = dict(game, issued="2026-12-18T22:00:00+00:00", model=TRUSTED["nhl"], spec=SPEC,
                probabilities={"v4": .51, "likelihood": .49}, features_through="2026-12-17")
    path = tmp_path / "nhl-99.json"
    path.write_text(json.dumps(pick))
    row = first_picks(tmp_path, [game])["99"]
    assert row["home_probability"] == .49 and "probabilities" not in row
    assert not first_picks(tmp_path, [dict(game, away_team_id=100)])
    for changes in [dict(issued=game["scheduled_time_utc"]), dict(spec="unknown"), dict(probabilities={"v4": .4})]:
        path.write_text(json.dumps({**pick, **changes}))
        assert not first_picks(tmp_path, [game])
