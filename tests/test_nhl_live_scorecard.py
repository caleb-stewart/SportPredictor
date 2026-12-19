import datetime as dt
import json

from scripts.nhl_live_scorecard import BEGIN, MODEL, SPEC, VERSION, grade, observe


def test_only_matching_pregame_api_observations_count_and_missing_is_a_miss(tmp_path):
    folder = tmp_path / "web"
    folder.mkdir()
    private = tmp_path / "online-picks"
    private.mkdir()
    game = dict(game_id=10, game_date="2026-12-19", home_team_id=1, away_team_id=2,
                scheduled_time_utc=BEGIN.isoformat(), status="Scheduled", provider_final=False,
                provider_pending_final=False, home_goal_count=None, away_goal_count=None)
    record = dict(**game, model=MODEL, spec=SPEC, league_id=4, issued=(BEGIN-dt.timedelta(hours=1)).isoformat(),
                  features_through="2026-12-18", probabilities={"likelihood": .6})
    (private / "nhl-10.json").write_text(json.dumps(record))
    pick = dict(version=VERSION, method="likelihood", features_through="2026-12-18",
                issued=record["issued"], home_probability=.6, winner_side="home")
    item = dict(**game, league_code="nhl", home_team={"provider_team_id": 1}, away_team={"provider_team_id": 2},
                resolution_state="scheduled", is_final=False, final_score={"home": None, "away": None},
                model_pick=pick)

    def snapshot(minutes):
        observe(tmp_path, folder, [game], json.dumps({"games": [item]}).encode(), BEGIN-dt.timedelta(minutes=minutes))

    snapshot(9)
    item["model_replay"] = item.pop("model_pick")
    snapshot(20)
    item["model_pick"] = dict(pick, home_probability=.59)
    snapshot(20)
    assert not list(folder.iterdir())
    item["model_pick"] = pick
    snapshot(20)
    path = folder / "web-10.json"
    before = path.read_bytes()
    snapshot(10)
    assert path.read_bytes() == before
    final = dict(game, provider_final=True, verified_stats=True, home_goal_count=3, away_goal_count=2)
    rows = [final, dict(final, game_id=11), dict(final, game_id=12, verified_stats=False)]
    result = grade(tmp_path, folder, rows, BEGIN, True)
    assert result["correct"] == 1 and result["accuracy"] == .5
    assert result["missing"] == [11] and result["awaiting_verification"] == [12]
    assert result["shortfall"] == 1
    path.unlink()
    assert grade(tmp_path, folder, rows, BEGIN, True)["correct"] == 0
    assert grade(tmp_path, folder, rows, BEGIN)["correct"] == 1
