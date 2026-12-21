import datetime as dt

import pandas as pd
import pytest

from scripts import nhl_combination_trial as trial
from scripts.export_final_replays import optional_history
from scripts.nhl_aligned_elo import eligible
from scripts.nhl_consensus import MODEL, SPEC, save, stamp

NOW = stamp("2026-12-21T18:15:00Z")
GAME = dict(game_id=2026020585, home_team_id=10, away_team_id=15, game_date="2026-12-21",
            scheduled_time_utc="2026-12-21T19:00:00Z", league_id=4, provider_final=False,
            provider_pending_final=False, home_goal_count=None, away_goal_count=None)


def test_elo_deadline_and_rollout():
    assert eligible(GAME, NOW)
    assert not eligible(GAME, NOW+dt.timedelta(minutes=36))
    assert not eligible(dict(GAME, game_date="2026-12-20"), NOW)
    assert not eligible(dict(GAME, away_goal_count=0), NOW)


def test_replay_uses_only_available_optional_data(tmp_path):
    games = pd.DataFrame(columns=["game_id", "home_team_id", "away_team_id", "game_date"])
    save(tmp_path/"quality-a.json", dict(quality={"17":[1., 2.]}, retrieved=NOW.isoformat()))
    later = (NOW+dt.timedelta(seconds=1)).isoformat()
    save(tmp_path/"quality-b.json", dict(quality={"17":[3., 4.]}, retrieved=later))
    (tmp_path/"nhl").mkdir()
    save(tmp_path/"nhl/a.json", dict(retrieved=later))
    values, goalies = optional_history(tmp_path, games, asof=NOW)
    assert list(values[17]) == [1., 2.] and not goalies


def test_aligned_elo_requires_exact_original_snapshot_and_all_components(tmp_path):
    issued = (NOW-dt.timedelta(hours=7)).isoformat()
    base = dict(GAME, model=MODEL, spec=SPEC, snapshot="source", issued=issued, features_through="2026-12-19",
                probabilities=dict.fromkeys(trial.NAMES[:5], .51))
    elo = dict(GAME, league="nhl", schedule="source", spec=trial.ELO, base_issued=issued, base_spec=SPEC,
               issued=NOW.isoformat(), model_sha256=MODEL, features_through=base["features_through"],
               scheduled=GAME["scheduled_time_utc"], reference=base["probabilities"],
               probabilities=dict(v4=.51, k10_r50__svm=.54, linked__svm=.52))
    for folder in ("elo-trial", trial.ALIGNED_FOLDER, "nhl-period-trial", "nhl-penalty-trial"):
        (tmp_path/folder).mkdir()
    save(tmp_path/"elo-trial/nhl-2026020585.json", elo)
    shared = dict(GAME, issued=NOW.isoformat(), features_through="2026-12-20",
                  baseline=.51, base_issued=issued, base_version=trial.VERSION)
    save(tmp_path/"nhl-period-trial/pick-2026020585.json", dict(shared, digest=trial.REGULATION, single=.55))
    save(tmp_path/"nhl-penalty-trial/pick-2026020585.json", dict(shared, digest=trial.PENALTY, penalty=.54))
    with pytest.raises(FileNotFoundError):
        trial.inputs(tmp_path, GAME, base, NOW)
    path = tmp_path/trial.ALIGNED_FOLDER/"nhl-2026020585.json"
    save(path, elo)
    assert trial.inputs(tmp_path, GAME, base, NOW)[0]["linked__svm"] == .52
    for changes in [dict(schedule="different"), dict(reference=dict(base["probabilities"], poisson=.52)),
                    dict(base_issued=NOW.isoformat()), dict(features_through="2026-12-20"),
                    dict(issued=(NOW+dt.timedelta(minutes=1)).isoformat())]:
        save(path, dict(elo, **changes), True)
        with pytest.raises(ValueError):
            trial.inputs(tmp_path, GAME, base, NOW)
