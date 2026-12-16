"""Import completed NHL regular seasons from league schedules and team game reports."""

from __future__ import annotations

import datetime as dt
import logging
from collections import Counter
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from db.models import ChlGame, ChlIngestRun, ChlTeam
from services.nhl_client import NhlClient
from services.nhl_ingest import (
    NhlIngestError,
    _has_verified_stats,
    _is_final,
    _league_id,
    _write_game,
    nhl_writer_lock,
    normalize_nhl_completed_game,
)

LOGGER = logging.getLogger(__name__)
REPORTS = ("summary", "powerplay", "faceoffwins")


def _report_index(report: str, rows: list[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    index = {(row["gameId"], row["teamId"]): row for row in rows}
    if len(index) != len(rows):
        raise NhlIngestError(f"NHL {report} report repeated a game and team")
    return index


def _whole_number(value: Any) -> int:
    if not isinstance(value, (int, float)) or value < 0 or int(value) != value:
        raise ValueError(f"Expected a nonnegative count, received {value!r}")
    return int(value)


def _normalize_report_game(
    game: dict[str, Any],
    reports: dict[str, dict[tuple[int, int], dict[str, Any]]],
    client: NhlClient | None = None,
) -> dict[str, Any]:
    game_id = game["id"]
    stats: dict[str, dict[str, Any]] = {
        category: {"category": category} for category in ("sog", "powerPlay", "faceoffWins")
    }
    faceoff_wins = {}
    for side, home_road in (("home", "H"), ("away", "R")):
        team_id = game[f"{side}Team"]["id"]
        try:
            summary, power_play, faceoffs = (reports[name][(game_id, team_id)] for name in REPORTS)
            if any(row["gameDate"] != game["gameDate"] or row["homeRoad"] != home_road
                   for row in (summary, power_play, faceoffs)):
                raise ValueError("team, date or home/away assignment differs from the schedule")
            wins = _whole_number(faceoffs["faceoffsWon"])
            losses = _whole_number(faceoffs["faceoffsLost"])
            total = _whole_number(faceoffs["totalFaceoffs"])
            if wins + losses != total:
                raise ValueError("faceoff wins and losses differ from the reported total")
            stats["sog"][f"{side}Value"] = _whole_number(summary["shotsForPerGame"])
            stats["powerPlay"][f"{side}Value"] = (
                f"{_whole_number(power_play['powerPlayGoalsFor'])}/{_whole_number(power_play['ppOpportunities'])}"
            )
            faceoff_wins["home" if side == "home" else "visiting"] = wins
            stats["faceoffWins"][f"{side}Value"] = f"{wins}/{total}"
        except (KeyError, ValueError) as exc:
            raise NhlIngestError(f"Invalid NHL {side} report for game {game_id}: {exc}") from exc

    # The schedule supplies official final scores, including the shootout
    # winner's credited goal. The team reports supply individual game stats.
    normalized = normalize_nhl_completed_game(game, team_game_stats=list(stats.values()))
    source = "nhl_stats"
    if client is not None and not normalized["values"]["fow"]:
        # A team report can disagree on the denominator (e.g. 2021020224).
        # Require internally consistent period totals and both original win counts.
        normalized = normalize_nhl_completed_game(
            game, team_game_stats=list(stats.values()),
            faceoff_summary_html=client.get_faceoff_summary_report(game_id),
        )
        if normalized["values"]["fow"] != faceoff_wins:
            raise NhlIngestError(f"NHL faceoff reports disagree on wins for game {game_id}")
        source = "nhl_stats_with_faceoff_summary"
    if not normalized["stats_complete"]:
        raise NhlIngestError(f"NHL reports do not contain complete team stats for game {game_id}")
    normalized["values"]["scorebar_snapshot"]["_team_stats"]["source"] = source
    normalized["values"].pop("scoring_breakdown", None)
    normalized["update_values"].pop("scoring_breakdown", None)
    return normalized


def _load_regular_season(client: NhlClient, season_start: int) -> tuple[list[dict[str, Any]], dt.date, dt.date]:
    season_id = season_start * 10000 + season_start + 1
    reports = {}
    for name in REPORTS:
        reports[name] = _report_index(name, client.get_regular_season_team_report(season_id, name))
        LOGGER.info("NHL season %s %s team report: %s rows", season_id, name, len(reports[name]))

    anchor = min(dt.date.fromisoformat(row["gameDate"]) for row in reports["summary"].values())
    start, end = client.get_regular_season_dates(anchor)
    if start.year != season_start or end.year != season_start + 1 or end >= dt.date.today():
        raise NhlIngestError(f"NHL regular season {season_id} has not ended or has invalid dates")

    games = {}
    for offset in range((end - start).days + 1):
        date = start + dt.timedelta(days=offset)
        for game in client.get_schedule_for_date(date):
            if game.get("season") != season_id or game.get("gameType") != 2:
                continue
            if not _is_final(game) or game["id"] in games:
                raise NhlIngestError(f"Non-final or duplicate game {game['id']} in NHL season {season_id}")
            games[game["id"]] = game

    team_games = {
        (game["id"], game[f"{side}Team"]["id"]) for game in games.values() for side in ("home", "away")
    }
    for name, report in reports.items():
        missing = team_games - report.keys()
        extra = report.keys() - team_games
        if missing or extra:
            raise NhlIngestError(
                f"NHL season {season_id} {name} differs from the schedule: "
                f"{len(missing)} missing and {len(extra)} extra team-games"
            )
    if len(team_games) != 2 * len(games):
        raise NhlIngestError(f"NHL season {season_id} has an invalid team pairing")

    # This importer targets the 32-team, 82-game regular seasons since 2021.
    team_counts = Counter(team_id for _, team_id in team_games)
    if len(team_counts) != 32 or set(team_counts.values()) != {82}:
        raise NhlIngestError(f"NHL season {season_id} does not have 82 finals for all 32 teams")
    return [_normalize_report_game(game, reports, client) for game in games.values()], start, end


def import_nhl_regular_season(db: Session, season_start: int, *, dry_run: bool = False) -> dict[str, Any]:
    if not 2021 <= season_start < dt.date.today().year:
        raise NhlIngestError("Choose the starting year of a completed 32-team NHL regular season")

    with NhlClient() as client:
        games, start, end = _load_regular_season(client, season_start)
    result: dict[str, Any] = {
        "season_start": season_start,
        "date_from": start.isoformat(),
        "date_to": end.isoformat(),
        "verified_games": len(games),
        "imported_games": 0,
        "existing_verified_games": 0,
        "dry_run": dry_run,
    }
    if dry_run:
        return result

    with nhl_writer_lock(db) as acquired:
        if not acquired:
            raise NhlIngestError("Another NHL writer is running. Retry the completed-season import.")
        league_id = _league_id(db)
        season_id = games[0]["values"]["season_id"]
        existing = {
            game.game_id: game for game in db.scalars(select(ChlGame).where(
                ChlGame.league_id == league_id,
                ChlGame.season_id == season_id,
            ))
        }
        archived_teams = {}
        for game in games:
            values = game["values"]
            current = existing.get(values["game_id"])
            if current and current.provider_final and _has_verified_stats(current.scorebar_snapshot):
                identity = ("game_date", "home_team_id", "away_team_id", "home_goal_count", "away_goal_count")
                if any(getattr(current, key) != values[key] for key in identity):
                    raise NhlIngestError(f"Official schedule disagrees with stored final {current.game_id}")
                result["existing_verified_games"] += 1
                continue
            for team in (game["home_team"], game["away_team"]):
                archived_teams[team["hockeytech_id"]] = team
            _write_game(db, league_id, game)
            result["imported_games"] += 1

        # Today's team identity comes from the live schedule. Fill missing
        # references without replacing up-to-date team names and logos.
        if archived_teams:
            db.execute(insert(ChlTeam).values([
                {"league_id": league_id, **team} for _, team in sorted(archived_teams.items())
            ]).on_conflict_do_nothing(index_elements=["league_id", "hockeytech_id"]))
        now = dt.datetime.now(dt.UTC)
        db.add(ChlIngestRun(
            league_id=league_id,
            status="completed",
            mode="nhl_regular_season_reports",
            started_at=now,
            completed_at=now,
            selected_season_ids=[season_id],
            counts_json=result,
        ))
        db.commit()
    return result
