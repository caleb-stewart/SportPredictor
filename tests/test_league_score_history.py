"""Exercise the real result queries with overlapping provider IDs and model rotation."""

import datetime as dt

import pytest
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session

from db.models import ChlGame, ChlPredictionRecord, ChlTeam
from services import leagues, prediction_pipeline


@compiles(JSONB, "sqlite")
def _json_type(*args, **kwargs):
    return "JSON"


DAY = dt.date(2025, 1, 10)
START = dt.datetime(2025, 1, 10, 20, tzinfo=dt.UTC)


@pytest.fixture()
def db():
    engine = create_engine("sqlite://")
    for model in (ChlTeam, ChlGame, ChlPredictionRecord):
        model.__table__.create(engine)
    with Session(engine) as session:
        for league in (1, 4):
            for n in (1, 2):
                session.add(ChlTeam(id=league * 10 + n, league_id=league,
                                    name=f"Team {league}-{n}", hockeytech_id=n))
            for n, status in enumerate(("Final", "Final OT", "Live", "Awaiting final", "Scheduled"), 1):
                session.add(ChlGame(
                    league_id=league, game_id=n, game_date=DAY if n != 2 else DAY - dt.timedelta(days=1),
                    scheduled_time_utc=START if n != 2 else None, status=status,
                    provider_final=True if n in (1, 4) else None, provider_pending_final=n == 4,
                    home_team_id=1, away_team_id=2,
                    home_goal_count=3 if n < 5 else None, away_goal_count=0 if n < 5 else None,
                ))
        for version, hours, correct in (("old", -3, False), ("chosen", -1, True),
                                         ("at-start", 0, False), ("late", 1, False), ("backfill", -0.5, False)):
            for k in (10, 15):
                session.add(ChlPredictionRecord(
                    league_id=1, game_id=1, home_team_id=11, away_team_id=12,
                    model_version=version, k_value=k, prediction_date=START + dt.timedelta(hours=hours),
                    created_at=START if version == "backfill" else None,
                    predicted_winner_id=11 if correct else 12, actual_winner_id=11, correct=correct,
                ))
        session.commit()
        yield session
    engine.dispose()


def results(db, league, result="all", **kwargs):
    return leagues.list_prediction_results_by_day(
        db, league, game_date_from=None, game_date_to=None, team_provider_id=1,
        result=result, days_per_page=1, include_k_breakdown=True, **kwargs,
    )


def test_score_only_games_do_not_generate_grades_or_cross_leagues(db):
    page = results(db, "nhl", page=1)
    assert page["total_days"] == 2
    day = page["items"][0]
    assert day["games_count"] == 1
    assert day["resolved_games_count"] == 0 and day["accuracy_pct"] is None
    game, = day["games"]
    assert game["home_team"]["name"] == "Team 4-1"
    assert game["final_score"] == {"home": 3, "away": 0}
    assert game["predictions_by_k"] == [] and game["consensus_correct"] is None
    assert results(db, "nhl", "incorrect", page=1)["total_days"] == 0
    assert results(db, "nhl", page=2)["items"][0]["games"][0]["game_id"] == 2
    recent = leagues.list_recent_result_days(db, "nhl", days=3, team_provider_id=None, as_of_date=DAY)
    assert len(recent["days"]) == 2


def test_pregame_run_is_consistent_across_filters_details_and_team_totals(db):
    day = results(db, "whl", "correct", page=1)["items"][0]
    assert day["accuracy_pct"] == 100 and day["resolved_games_count"] == 1
    assert results(db, "whl", "incorrect", page=1)["total_days"] == 0
    detail = leagues.get_game_detail(db, "whl", 1)
    for game in (day["games"][0], detail):
        assert [row["model_version"] for row in game["predictions_by_k"]] == ["chosen", "chosen"]
        assert game["consensus_correct"] is True
    assert leagues.get_game_detail(db, "nhl", 1)["predictions_by_k"] == []
    for league, graded in (("whl", 1), ("nhl", 0)):
        item = leagues.get_team_performance(db, league, team_provider_id=1, date_from=None, date_to=None)["item"]
        assert item["stats"]["final_wins"] == 2 and item["stats"]["resolved_games"] == graded
        page = leagues.list_prediction_results(
            db, league, game_date_from=None, game_date_to=None, team_provider_id=2,
            result="all", sort="prediction_date_desc", limit=1, offset=0,
        )
        assert page["total"] == 2 and page["has_more"]


def test_schedule_includes_unpredicted_games_and_excludes_finals(db):
    for league in ("nhl", "whl"):
        slate = leagues.get_next_predicted_slate(db, league, as_of_date=DAY, team_provider_id=1)
        assert {game["game_id"] for game in slate["games"]} == {3, 4, 5}
        assert slate["predictions_count"] == 0


def test_whl_skips_started_game_before_generating_new_picks(db, monkeypatch):
    game = db.query(ChlGame).filter_by(league_id=1, game_id=5).one()
    monkeypatch.setattr(prediction_pipeline, "get_upcoming_games", lambda *args, **kwargs: [game])
    run = prediction_pipeline.run_upcoming_predictions(db, DAY, "whl", refresh_schedule=False)
    assert run.skipped_games == 1 and run.predictions_written == 0


def test_live_nhl_snapshot_displays_zero_without_settling_game(db):
    game = db.query(ChlGame).filter_by(league_id=4, game_id=3).one()
    game.home_goal_count = game.away_goal_count = None
    game.scorebar_snapshot = {
        "id": 3, "gameState": "LIVE", "periodDescriptor": {"number": 3},
        "homeTeam": {"id": 1, "score": 1}, "awayTeam": {"id": 2, "score": 0},
    }
    db.flush()
    detail = leagues.get_game_detail(db, "nhl", 3)
    assert detail["resolution_state"] == "live" and detail["period"] == "3"
    assert detail["final_score"] == {"home": 1, "away": 0}
    assert not detail["is_final"] and detail["consensus_correct"] is None
    assert game.home_goal_count is None and game.away_goal_count is None
    game.scorebar_snapshot = {**game.scorebar_snapshot, "id": 4}
    assert leagues.get_game_detail(db, "nhl", 3)["final_score"]["home"] is None


def test_restore_requires_confirmation_and_preserves_final_and_pick(db):
    from scripts.restore_whl_finals import STATS, restore

    game = db.query(ChlGame).filter_by(league_id=1, game_id=3).one()
    game.season_id = "289"
    game.season_name = "Regular Season"
    db.add(ChlPredictionRecord(
        league_id=1, game_id=3, k_value=15, home_team_id=11, away_team_id=12,
        predicted_winner_id=12, ensemble_predicted_winner_id=11,
        model_version="unchanged", prediction_date=game.scheduled_time_utc - dt.timedelta(hours=2),
    ))
    db.flush()
    row = dict(game_id=3, game_date=str(DAY), season_id="289", home_team_id=1, away_team_id=2,
               home_goal_count=5, away_goal_count=2, provider_final=True, status="Final", period="3")
    row.update(dict.fromkeys(STATS))
    row.update(home_shots_on_goal_total=22, away_shots_on_goal_total=25)
    with pytest.raises(ValueError, match="Conflicting game data"):
        restore(db, {3: row}, {3: dict(row, away_goal_count=4)}, {})
    assert game.home_goal_count == 3
    with pytest.raises(ValueError, match="Invalid WHL final"):
        restore(db, {3: dict(row, provider_final=False)}, {3: row}, {})
    meta = dict(row, game_id=99, scheduled_time_utc=START.isoformat(), home_team="A",
                away_team="B", venue="Ice", game_number=9)
    records = {3: row, 99: meta}
    assert restore(db, records, records, {99: meta}) == {"inserted": 1, "completed": 1, "pregame_rows": 1}
    pick = db.query(ChlPredictionRecord).filter_by(game_id=3).one()
    assert pick.correct is False and pick.ensemble_correct is True
    assert pick.predicted_winner_id == 12 and pick.model_version == "unchanged"
    assert restore(db, records, records, {99: meta}) == {"already_final": 2}
    changed = {3: dict(row, home_goal_count=4)}
    with pytest.raises(ValueError, match="Conflicting game data"):
        restore(db, changed, changed, {})
    assert game.home_goal_count == 5


def _install_replays(monkeypatch, tmp_path, **updates):
    import gzip
    import json
    from services import model_replays

    row = {"date": str(DAY), "home": 1, "away": 2, "home_goals": 3, "away_goals": 0,
           "trained": "2024-06-15", "phase": "development", "home_probability": 0.4, **updates}
    data = {"version": model_replays.VERSION, "nhl": {"1": row, "3": row}, "whl": {"1": row}}
    path = tmp_path / "v4.json.gz"
    path.write_bytes(gzip.compress(json.dumps(data).encode()))
    monkeypatch.setattr(model_replays, "EXPORT", path)
    return path


def test_replay_is_independent_of_original_pick_and_grades(db, tmp_path, monkeypatch):
    from schemas.leagues import PredictionResultsByDayPageResponse, LeagueGameDetailResponse

    _install_replays(monkeypatch, tmp_path)
    for code in ("whl", "nhl"):
        page = PredictionResultsByDayPageResponse.model_validate(results(db, code, page=1))
        day, = page.items
        game, = day.games
        pick = game.model_replay
        assert pick.winner_side == "away" and not pick.correct
        assert pick.home_probability == .4 and pick.trained_through.year == 2024
        assert game.consensus_correct is (True if code == "whl" else None)
        assert day.resolved_count == int(code == "whl")
        assert results(db, code, "incorrect", page=1)["total_days"] == 0
        assert LeagueGameDetailResponse.model_validate(leagues.get_game_detail(db, code, 1)).model_replay == pick
        assert leagues.get_game_detail(db, code, 3)["model_replay"] is None
        seasons = leagues.list_replay_seasons(db, code, team_provider_id=1)
        assert seasons == [dict(start_year=2024, games=1, correct=0, last_game=DAY, development=True,
                                label="V4", version="v4-20261214")]
        assert leagues.list_replay_seasons(db, code, team_provider_id=123) == []
        stats = leagues.get_team_performance(db, code, team_provider_id=2, date_from=None, date_to=None)["item"]["stats"]
        assert stats["replay_games"] == 1 and stats["replay_correct"] == 0


@pytest.mark.parametrize("changes", [
    {"home": 5}, {"away": 4}, {"away_goals": 1}, {"date": "2025-01-11"},
    {"trained": str(DAY)}, {"home_probability": 1.1}, {"home_probability": float("nan")},
])
def test_reject_mismatched_or_unsafe_replay_without_losing_score(db, tmp_path, monkeypatch, changes):
    _install_replays(monkeypatch, tmp_path, **changes)
    game = results(db, "nhl", page=1)["items"][0]["games"][0]
    assert game["model_replay"] is None and game["final_score"]["home"] == 3


def test_replay_cache_recovers_after_atomic_replacement(db, tmp_path, monkeypatch):
    path = _install_replays(monkeypatch, tmp_path)
    assert leagues.get_game_detail(db, "nhl", 1)["model_replay"]
    backup = path.rename(tmp_path / "saved")
    assert leagues.list_replay_seasons(db, "nhl") == []
    path.write_bytes(b"corrupt")
    assert leagues.list_replay_seasons(db, "nhl") == []
    backup.replace(path)
    assert leagues.list_replay_seasons(db, "nhl")[0]["games"] == 1


def test_empty_slate_returns_distinct_verified_history(db):
    from schemas.leagues import NextSlateResponse

    response = NextSlateResponse.model_validate(leagues.get_next_predicted_slate(
        db, "nhl", as_of_date=DAY + dt.timedelta(days=1), team_provider_id=1
    ))
    assert response.games == [] and response.predictions_count == response.preview_count == 0
    assert response.recent_results.game_date == DAY
    assert response.recent_results.games[0].is_final
    missing = leagues.get_next_predicted_slate(db, "nhl", as_of_date=DAY, team_provider_id=99)
    assert missing["recent_results"] is None


def test_preview_requires_exact_unstarted_match_and_does_not_grade(db, monkeypatch, tmp_path):
    import json
    from services import model_previews
    from schemas.leagues import NextSlateResponse

    game = db.query(ChlGame).filter_by(game_id=5, league_id=4).one()
    # Use a fixed clock so this test also exercises dates after the model season.
    class Clock(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 18, 22, tzinfo=dt.UTC)

    monkeypatch.setattr(model_previews.dt, "datetime", Clock)
    now = Clock.now()
    start = now + dt.timedelta(hours=2)
    game.game_date = now.date()
    game.scheduled_time_utc = start
    db.flush()
    row = dict(game_date=str(game.game_date), home_team_id=1, away_team_id=2, issued=now.isoformat(),
               scheduled_time_utc=start.isoformat(), home_probability=.41, features_through="2026-12-17")
    path = tmp_path / "v4.json"
    monkeypatch.setattr(model_previews, "EXPORT", path)

    def save(**changes):
        temp = tmp_path / "temp"
        temp.write_text(json.dumps({"version": "v4-20261214", "nhl": {"5": {**row, **changes}}}))
        temp.replace(path)

    save()
    slate = NextSlateResponse.model_validate(leagues.get_next_predicted_slate(
        db, "nhl", as_of_date=now.date(), team_provider_id=None))
    assert slate.preview_count == 1 and slate.predictions_count == slate.published_games_count == 0
    assert slate.games[0].model_preview.winner_side == "away"
    assert slate.games[0].consensus_correct is None
    assert model_previews.preview_for(game, "nhl", "live") is None
    assert model_previews.preview_for(game, "whl", "scheduled") is None
    for changes in (dict(issued=start.isoformat()), dict(features_through=str(now.date())),
                    dict(home_team_id=100), dict(home_probability=1.1), dict(scheduled_time_utc=now.isoformat())):
        save(**changes)
        assert model_previews.preview_for(game, "nhl", "scheduled") is None
    path.write_text("unreadable")
    assert model_previews.preview_for(game, "nhl", "scheduled") is None


def test_active_model_changes_without_restart_and_keeps_replay_separate(db, monkeypatch, tmp_path):
    import gzip
    import json
    from services import model_release
    from schemas.leagues import LeagueGameDetailResponse, NextSlateResponse

    monkeypatch.setattr(model_release, "ROOT", tmp_path)
    directory = tmp_path / "nhl"
    directory.mkdir()
    pick = dict(home_probability=.49, issued=(START - dt.timedelta(hours=1)).isoformat(),
                features_through="2025-01-09", game_date=str(DAY), scheduled_time_utc=START.isoformat(),
                home_team_id=1, away_team_id=2)
    replay = dict(home_probability=.6, date=str(DAY), home=1, away=2, home_goals=3, away_goals=0,
                  trained="2025-01-09", phase="frozen")

    def install(version, **changes):
        data = dict(schema=1, version=version, label=version.upper(), method="adaptive", league="nhl",
                    generated=START.isoformat(), picks={str(i): {**pick, **changes} for i in (1, 3, 5)},
                    replays={"1": replay})
        path = directory / (version + ".json.gz")
        path.write_bytes(gzip.compress(json.dumps(data).encode()))
        link = directory / "new"
        link.symlink_to(path.name)
        link.replace(directory / "active")

    install("v5")
    assert model_release.active("whl") is None
    slate = NextSlateResponse.model_validate(leagues.get_next_predicted_slate(
        db, "nhl", as_of_date=DAY, team_provider_id=None))
    assert slate.model_pick_count == 2 and slate.preview_count == slate.published_games_count == 0
    assert all(g.model_pick.winner_side == "away" and g.model_pick.correct is None
               for g in slate.games if g.game_id in (3, 5))
    game = LeagueGameDetailResponse.model_validate(leagues.get_game_detail(db, "nhl", 1))
    assert game.model_pick.label == "V5" and game.model_pick.correct is False
    assert game.model_replay.version == "v5" and game.model_replay.correct is True
    assert game.consensus_correct is None and game.predictions_by_k == []
    assert leagues.list_replay_seasons(db, "nhl")[0]["label"] == "V5"
    install("v6", home_probability=.76)
    assert leagues.get_game_detail(db, "nhl", 1)["model_pick"]["correct"]
    install("v7", home_team_id=3)
    assert leagues.get_game_detail(db, "nhl", 1)["model_pick"] is None
    install("v8", issued=START.isoformat())
    assert model_release.active("nhl") is None
    assert leagues.get_game_detail(db, "nhl", 1)["final_score"]["home"] == 3
    (directory / "active").unlink()
    assert model_release.active("nhl") is None


@pytest.fixture
def release_cli(monkeypatch):
    import importlib.util
    from pathlib import Path
    folder = Path(__file__).resolve().parents[1] / "ops" / "league-data"
    monkeypatch.syspath_prepend(str(folder))
    spec = importlib.util.spec_from_file_location("rollover", folder / "model.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


def test_status_before_first_release_is_read_only(tmp_path, monkeypatch, capsys, release_cli):
    import sys

    monkeypatch.setattr(release_cli, "REPORTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["model.py", "whl", "status"])
    release_cli.main()
    assert capsys.readouterr().out.strip() == "whl baseline previous baseline"
    assert not (tmp_path / "model-releases").exists()


def test_failed_activation_restores_previous_selection(tmp_path, monkeypatch, release_cli):
    cli = release_cli
    directory = tmp_path / "nhl"
    directory.mkdir()
    cli.point(directory / "active", "v4")
    monkeypatch.setattr(cli, "fetch", lambda path: [] if path.endswith("replays") else {"games": []})
    monkeypatch.setattr(cli, "preflight", lambda *args: {})
    seen = []

    def probe(league, version, minimum, data):
        seen.append(cli.target(directory / "active"))
        if version == "v5":
            raise RuntimeError("failed check")

    monkeypatch.setattr(cli, "verify", probe)
    with pytest.raises(RuntimeError):
        cli.switch(directory, "activate", "v5")
    assert seen == ["v5", "v4"]
    assert cli.target(directory / "active") == "v4"
    cli.switch(directory, "activate", "v6")
    assert cli.target(directory / "previous") == "v4"
    monkeypatch.setattr(cli, "read", lambda *args: {})
    cli.switch(directory, "rollback", None)
    assert cli.target(directory / "active") == "v4"
