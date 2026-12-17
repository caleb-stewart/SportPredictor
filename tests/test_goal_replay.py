import datetime as dt
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from scripts import goal_trial
from scripts.goal_replay import RATES, fit_goals, freeze, matchups, win_probability
from services.trainer import build_base_estimator
from tests.test_strength_replay import games


def test_pregame_features_and_order():
    rows = games()
    expected = matchups(rows)
    changed = rows.copy()
    changed.loc[2, "home_goal_count"] = 8
    changed.loc[2, "home_shots_on_goal_total"] = 52
    pd.testing.assert_frame_equal(matchups(changed).iloc[:4], expected.iloc[:4])
    pd.testing.assert_frame_equal(matchups(rows.iloc[[1, 0, 3, 2, 4]]).sort_index(), expected)
    pd.testing.assert_frame_equal(matchups(rows.iloc[:2], changed.iloc[2:4]), expected.iloc[:4])
    with pytest.raises(ValueError, match="follow"):
        matchups(rows, rows.iloc[:1])
    rows.loc[0, "away_team_id"] = 3
    with pytest.raises(ValueError, match="Ambiguous"):
        matchups(rows)


def test_goal_probabilities_and_exact_frozen_rates():
    assert win_probability(3, 3) == pytest.approx(0.5)
    assert win_probability(3, 2) + win_probability(2, 3) == pytest.approx(1)
    assert win_probability(3, 2) > 0.5
    frame = games().set_index("game_id").join(matchups(games()))
    frame["edge"] = np.arange(len(frame))
    spec = freeze(frame, ["edge"])
    model = fit_goals(frame, ["edge"])
    row = frame.iloc[-1].to_dict()
    predictions, rates = goal_trial.forecast({"edge": row["edge"]}, row, spec, 0.6)
    for side, sign in (("home", 1), ("away", -1)):
        x = [sign, sign * row["edge"], *[row[side + "_" + k] for k in RATES]]
        assert rates[side] == pytest.approx(model.predict([x])[0])
    assert predictions["pool"] == pytest.approx((0.6 + predictions["poisson"]) / 2)


def test_goal_receipt_is_matched_immutable_and_excludes_moved_games(tmp_path, monkeypatch):
    now = dt.datetime.now(dt.UTC)
    day = now.date() + dt.timedelta(days=1)
    monkeypatch.setattr(goal_trial, "END", str(day + dt.timedelta(days=1)))
    prev = now.date().isoformat()
    train = games()
    train["year"] = day.year
    train["game_date"] = pd.date_range(end=prev, periods=len(train))
    # Synthetic feature independent of fixture scores.
    model = build_base_estimator().fit(pd.DataFrame({"x": [0, 1]}), [0, 1])
    path = tmp_path / "private.joblib"
    joblib.dump({"games": train, "models": {"combined": model}, "columns": {"combined": ["x"]}}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    spec = {
        "league": "whl",
        "through": prev,
        "v4": digest,
        "weights": [0] * 5,
        "intercept": 1,
        "columns": ["x"],
    }
    raw = json.dumps(spec).encode()
    monkeypatch.setattr(goal_trial, "SPEC", hashlib.sha256(raw).hexdigest())
    target = tmp_path / "goals/final/whl-spec.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(raw)
    row = {"home_team_id": 1, "away_team_id": 2, "game_id": 88, "game_date": str(day)}
    start = (now + dt.timedelta(days=1)).isoformat()
    source = {
        **row,
        "league": "whl",
        "issued": now.isoformat(),
        "scheduled": start,
        "model_sha256": digest,
        "training_through": prev,
        "features_through": prev,
        "features": {"x": 1},
        "challenger": "combined",
        "source": "test",
        "snapshot": "first",
        "home_probability": {"combined": float(model.predict_proba(pd.DataFrame({"x": [1]}))[0, 1])},
    }
    (tmp_path / "whl-88.json").write_text(json.dumps(source))
    row.update(
        league_id=1,
        provider_pending_final=False,
        provider_final=False,
        home_goal_count=None,
        away_goal_count=None,
        scheduled_time_utc=start,
    )

    def run(schedule="first", missing=False):
        return goal_trial.run(tmp_path, tmp_path, tmp_path, day, [row], pd.DataFrame(), missing, schedule)

    assert run("changed")["issued"] == run(missing=True)["issued"] == 0
    assert run()["pending"] == 1
    record = tmp_path / "goal-trial/whl-88.json"
    original = record.read_bytes()
    assert run()["issued"] == 1
    assert record.read_bytes() == original
    row.update(provider_final=True, home_goal_count=3, away_goal_count=2)
    assert run()["settled"] == 1
    row.update(scheduled_time_utc=(now + dt.timedelta(hours=23)).isoformat())
    assert run()["excluded"] == 1
