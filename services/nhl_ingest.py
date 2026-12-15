from __future__ import annotations

import datetime as dt
import logging
import re
import uuid
from contextlib import contextmanager
from html.parser import HTMLParser
from typing import Any

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session
from sqlalchemy import delete, select, text

from db.models import ChlGame, ChlIngestGameFailure, ChlIngestRun, ChlTeam
from services.data_backend import ensure_chl_league, require_supported_league_code
from services.nhl_client import NhlClient, NhlClientError


class NhlIngestError(RuntimeError):
    pass


LOGGER = logging.getLogger(__name__)
NHL_BACKFILL_ADVISORY_LOCK = 907241631
FINAL_STATES = {"OFF", "FINAL"}
INACTIVE_SCHEDULE_STATES = {"PPD", "CNCL", "CANCELLED", "POSTPONED", "TBD"}


class _VisibleTextParser(HTMLParser):
    """Turn the NHL's table-heavy reports into searchable visible text."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"br", "tr", "p", "div", "td", "th"}:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"tr", "p", "div", "td", "th"}:
            self.parts.append(" ")


def _visible_text(html: str | None) -> str:
    parser = _VisibleTextParser()
    parser.feed(html or "")
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


def _text(value: Any) -> str | None:
    if isinstance(value, dict):
        value = value.get("default") or next(iter(value.values()), None)
    if value in (None, ""):
        return None
    value = str(value).strip()
    return value or None


def _int(value: Any) -> int | None:
    try:
        return None if value in (None, "") else int(value)
    except (TypeError, ValueError):
        return None


def _date(value: Any) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(value)[:10]) if value else None
    except ValueError:
        return None


def _datetime(value: Any) -> dt.datetime | None:
    if not value:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.UTC)
    except ValueError:
        return None


def _team_name(team: dict[str, Any]) -> str:
    place = _text(team.get("placeName"))
    common = _text(team.get("commonName"))
    return " ".join(part for part in (place, common) if part) or str(team.get("abbrev") or team.get("id"))


def _team_payload(team: dict[str, Any]) -> dict[str, Any]:
    team_id = _int(team.get("id"))
    if team_id is None:
        raise NhlIngestError(f"NHL game contains a team without an id: {team!r}")
    return {
        "hockeytech_id": team_id,  # provider-neutral id kept for schema compatibility
        "name": _team_name(team),
        "city": _text(team.get("placeName")),
        "team_name": _text(team.get("commonName")),
        "conference": None,
        "division": None,
        "logo_url": _text(team.get("logo")),
        "active": True,
    }


def _stat_pair(value: Any, separator: str = "/") -> tuple[int, int] | None:
    match = re.fullmatch(rf"\s*(\d+)\s*{separator}\s*(\d+)\s*", str(value))
    if match is None:
        return None
    won, total = (int(part) for part in match.groups())
    return (won, total) if won <= total else None


def _team_metrics(power_home, power_away, faceoff_home, faceoff_away) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    if power_home is not None and power_away is not None:
        metrics["power_play"] = {
            "goals": {"home": power_home[0], "visiting": power_away[0]},
            "total": {"home": power_home[1], "visiting": power_away[1]},
        }
        metrics["power_play_percentages"] = {
            "home": power_home[0] / power_home[1] if power_home[1] else 0.0,
            "visiting": power_away[0] / power_away[1] if power_away[1] else 0.0,
        }
    if (faceoff_home and faceoff_away and faceoff_home[1] > 0
            and faceoff_home[1] == faceoff_away[1] == faceoff_home[0] + faceoff_away[0]):
        metrics["fow"] = {"home": faceoff_home[0], "visiting": faceoff_away[0]}
        metrics["faceoff_percentages"] = {
            "home": faceoff_home[0] / faceoff_home[1],
            "visiting": faceoff_away[0] / faceoff_away[1],
        }
    return metrics


def parse_nhl_report_metrics(game_summary_html: str | None, faceoff_summary_html: str | None) -> dict[str, Any]:
    game_summary = _visible_text(game_summary_html)
    power_plays = re.findall(
        r"Power Plays\s*\(Goals-Opp\./PPTime\)\s*(\d+\s*-\s*\d+)",
        game_summary,
        flags=re.IGNORECASE,
    )
    if len(power_plays) < 2:
        legacy = re.findall(r"\bT\s+(\d+-\d+)\s+(\d+-\d+)\s+T\s+\d+:\d+\s+\d+:\d+", game_summary)
        power_plays = list(legacy[-1]) if legacy else []
    # Each team also has a zone breakdown with a TOT row. Restrict extraction
    # to the period totals section before the word Zone for each team.
    sections = re.findall(r"\bPer\s+EV\s+PP\s+SH\s+TOT\b(.*?)\bZone\b", _visible_text(faceoff_summary_html), flags=re.IGNORECASE)
    faceoffs = []
    for section in sections[:2]:
        totals = re.findall(r"(\d+\s*-\s*\d+)\s*/\s*\d+\s*%", section.partition("TOT")[2])
        if totals:
            faceoffs.append(_stat_pair(totals[-1], "-"))
    metrics = _team_metrics(
        _stat_pair(power_plays[1], "-") if len(power_plays) == 2 else None,
        _stat_pair(power_plays[0], "-") if len(power_plays) == 2 else None,
        faceoffs[1] if len(faceoffs) == 2 else None,
        faceoffs[0] if len(faceoffs) == 2 else None,
    )
    return {**metrics, "complete": "power_play" in metrics and "fow" in metrics}


def _structured_team_metrics(team_game_stats: list[dict[str, Any]]) -> dict[str, Any]:
    by_category = {row.get("category"): row for row in team_game_stats}
    power_plays = by_category.get("powerPlay", {})
    faceoffs = by_category.get("faceoffWins", {})
    return _team_metrics(
        _stat_pair(power_plays.get("homeValue")),
        _stat_pair(power_plays.get("awayValue")),
        _stat_pair(faceoffs.get("homeValue")),
        _stat_pair(faceoffs.get("awayValue")),
    )


def _season_name(season: Any, game_type: Any) -> str | None:
    season_text = str(season or "")
    if len(season_text) != 8 or not season_text.isdigit():
        return None
    labels = {1: "Preseason", 2: "Regular Season", 3: "Playoffs", 4: "All-Star"}
    label = labels.get(_int(game_type) or 2, "Season")
    return f"{season_text[:4]}-{season_text[6:]} {label}"


def _scoring_breakdown(landing: dict[str, Any], home_abbrev: str | None, away_abbrev: str | None) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {"home": {}, "visiting": {}}
    scoring = (landing.get("summary") or {}).get("scoring") or []
    for period in scoring:
        period_number = _text((period.get("periodDescriptor") or {}).get("number")) or "0"
        for goal in period.get("goals") or []:
            abbrev = _text((goal.get("teamAbbrev") or goal.get("team") or {}))
            if abbrev == home_abbrev:
                side = "home"
            elif abbrev == away_abbrev:
                side = "visiting"
            elif goal.get("isHome") is True:
                side = "home"
            elif goal.get("isHome") is False:
                side = "visiting"
            else:
                continue
            result[side][period_number] = result[side].get(period_number, 0) + 1
    return result


def _base_game_values(game: dict[str, Any], landing: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    source = landing or game
    home = source.get("homeTeam") or game.get("homeTeam") or {}
    away = source.get("awayTeam") or game.get("awayTeam") or {}
    game_id = _int(source.get("id") or game.get("id"))
    game_date = _date(source.get("gameDate") or game.get("gameDate"))
    if game_id is None or game_date is None:
        raise NhlIngestError(f"NHL game is missing id/date: {source!r}")

    home_id = _int(home.get("id"))
    away_id = _int(away.get("id"))
    if home_id is None or away_id is None:
        raise NhlIngestError(f"NHL game is missing home/away team ids: {source!r}")
    game_type = _int(source.get("gameType") or game.get("gameType")) or 2
    state = str(source.get("gameState") or game.get("gameState") or "").upper()
    schedule_state = str(source.get("gameScheduleState") or game.get("gameScheduleState") or "").upper()
    if schedule_state in INACTIVE_SCHEDULE_STATES:
        status = schedule_state
    elif state in FINAL_STATES:
        status = "Awaiting final"
    else:
        status = {"FUT": "Scheduled", "LIVE": "Live", "CRIT": "Live", "PRE": "Pre-game"}.get(state, state or "Scheduled")
    scheduled_time = _datetime(source.get("startTimeUTC") or game.get("startTimeUTC"))

    values: dict[str, Any] = {
        "game_id": game_id,
        "season_id": str(source.get("season") or game.get("season") or "") or None,
        "season_name": _season_name(source.get("season") or game.get("season"), game_type),
        "game_date": game_date,
        "venue": _text((source.get("venue") or game.get("venue") or {}).get("default")) if isinstance(source.get("venue") or game.get("venue"), dict) else _text(source.get("venue") or game.get("venue")),
        "status": status,
        "provider_final": False,
        "provider_pending_final": status == "Awaiting final",
        "home_team": _team_name(home),
        "away_team": _team_name(away),
        "home_team_id": home_id,
        "away_team_id": away_id,
        "game_number": int(str(game_id)[-4:]),
        "scheduled_time_utc": scheduled_time,
        "scorebar_snapshot": source,
    }
    update_values = {key: value for key, value in values.items() if key not in {"game_id", "scorebar_snapshot"} and value is not None}
    update_values["scorebar_snapshot"] = source
    return _team_payload(home), _team_payload(away), {"values": values, "update_values": update_values}


def normalize_nhl_schedule_game(game: dict[str, Any]) -> dict[str, Any]:
    home_team, away_team, payload = _base_game_values(game)
    return {"home_team": home_team, "away_team": away_team, **payload}


def normalize_nhl_completed_game(
    landing: dict[str, Any],
    *,
    team_game_stats: list[dict[str, Any]] | None = None,
    game_summary_html: str | None = None,
    faceoff_summary_html: str | None = None,
) -> dict[str, Any]:
    home_team, away_team, payload = _base_game_values(landing, landing)
    values = payload["values"]
    structured = _structured_team_metrics(team_game_stats or [])
    metrics = {**parse_nhl_report_metrics(game_summary_html, faceoff_summary_html), **structured}
    shots = next((row for row in team_game_stats or [] if row.get("category") == "sog"), {})
    home = landing.get("homeTeam") or {}
    away = landing.get("awayTeam") or {}
    home_score = _int(home.get("score"))
    away_score = _int(away.get("score"))
    home_sog = _int(home.get("sog", shots.get("homeValue")))
    away_sog = _int(away.get("sog", shots.get("awayValue")))
    is_final = values["provider_pending_final"] and home_score is not None and away_score is not None and home_score != away_score
    if not is_final:
        raise NhlIngestError(f"NHL game {landing.get('id')} does not have a confirmed final score")
    stats_complete = ("power_play" in metrics and "fow" in metrics
                      and home_sog is not None and away_sog is not None)
    values.update(
        {
            "status": "Final",
            "provider_final": True,
            "provider_pending_final": False,
            "home_goal_count": home_score,
            "away_goal_count": away_score,
            "scoring_breakdown": _scoring_breakdown(landing, _text(home.get("abbrev")), _text(away.get("abbrev"))),
            "shots_on_goal": ({"home": {"total": home_sog}, "visiting": {"total": away_sog}}
                              if home_sog is not None and away_sog is not None else None),
            "period": _text((landing.get("periodDescriptor") or {}).get("number")),
            "power_play": metrics.get("power_play"),
            "fow": metrics.get("fow"),
            "home_power_play_percentage": (metrics.get("power_play_percentages") or {}).get("home"),
            "away_power_play_percentage": (metrics.get("power_play_percentages") or {}).get("visiting"),
            "home_faceoff_win_percentage": (metrics.get("faceoff_percentages") or {}).get("home"),
            "away_faceoff_win_percentage": (metrics.get("faceoff_percentages") or {}).get("visiting"),
            "home_shots_on_goal_total": home_sog,
            "away_shots_on_goal_total": away_sog,
            "scorebar_snapshot": {
                **landing,
                "_provider": "nhl",
                "_team_stats": {
                    "complete": stats_complete,
                    "source": ("gamecenter" if "power_play" in structured and "fow" in structured else "reports"),
                },
            },
        }
    )
    payload["update_values"] = {key: value for key, value in values.items() if key != "game_id" and value is not None}
    return {"home_team": home_team, "away_team": away_team, **payload, "stats_complete": stats_complete}



def _league_id(db: Session) -> int:
    try:
        return int(ensure_chl_league(db, "nhl").id)
    except Exception as exc:  # noqa: BLE001
        raise NhlIngestError("NHL league row is missing or the canonical tables are not migrated.") from exc


def _write_team(db: Session, league_id: int, payload: dict[str, Any]) -> None:
    db.execute(
        insert(ChlTeam)
        .values(league_id=league_id, **payload)
        .on_conflict_do_update(
            index_elements=["league_id", "hockeytech_id"],
            set_={key: value for key, value in payload.items() if key != "hockeytech_id"},
        )
    )


def _write_game(db: Session, league_id: int, payload: dict[str, Any]) -> None:
    db.execute(
        insert(ChlGame)
        .values(league_id=league_id, **payload["values"])
        .on_conflict_do_update(
            index_elements=["league_id", "game_id"],
            set_=payload["update_values"],
            where=None if payload["values"]["provider_final"] else ChlGame.provider_final.is_not(True),
        )
    )


def _write_normalized_game(db: Session, league_id: int, normalized: dict[str, Any]) -> None:
    teams = (normalized["home_team"], normalized["away_team"])
    for team in sorted(teams, key=lambda row: row["hockeytech_id"]):
        _write_team(db, league_id, team)
    _write_game(db, league_id, normalized)


def _record_failure(
    db: Session,
    *,
    run_id: uuid.UUID,
    league_id: int,
    game_id: int,
    season_id: str | None,
    stage: str,
    error: Exception,
) -> None:
    """Keep an actionable retry ledger instead of silently leaving data gaps."""
    now = dt.datetime.now(dt.UTC)
    db.execute(
        insert(ChlIngestGameFailure)
        .values(
            run_id=run_id,
            league_id=league_id,
            game_id=game_id,
            season_id=season_id,
            stage=stage,
            attempts=1,
            last_error=str(error)[:4000],
            last_seen_at=now,
        )
        .on_conflict_do_update(
            index_elements=["run_id", "league_id", "game_id", "stage"],
            set_={
                "season_id": season_id,
                "attempts": ChlIngestGameFailure.attempts + 1,
                "last_error": str(error)[:4000],
                "last_seen_at": now,
            },
        )
    )


def _clear_failure(db: Session, *, run_id: uuid.UUID, league_id: int, game_id: int, stage: str) -> None:
    db.execute(
        delete(ChlIngestGameFailure).where(
            ChlIngestGameFailure.run_id == run_id,
            ChlIngestGameFailure.league_id == league_id,
            ChlIngestGameFailure.game_id == game_id,
            ChlIngestGameFailure.stage == stage,
        )
    )


def _optional_report(client: NhlClient, game_id: int | str, report_code: str) -> str | None:
    """Fetch an auxiliary report without discarding the primary game payload.

    NHL's older archive does not have every GS/FS report. Scores, teams, and
    shots from GameCenter are still valuable, so a missing report should make
    the row incomplete for model training rather than turn the whole game into
    a schedule-only record.
    """
    try:
        if report_code == "GS":
            return client.get_game_summary_report(game_id)
        return client.get_faceoff_summary_report(game_id)
    except NhlClientError as exc:
        LOGGER.warning(
            "Optional NHL report unavailable game_id=%s report=%s error=%s",
            game_id,
            report_code,
            exc,
        )
        return None


@contextmanager
def nhl_writer_lock(db: Session):
    # The connection that owns a session lock must stay checked out across commits.
    with db.get_bind().connect() as connection:
        params = {"lock_id": NHL_BACKFILL_ADVISORY_LOCK}
        acquired = bool(connection.scalar(text("SELECT pg_try_advisory_lock(:lock_id)"), params))
        connection.commit()
        try:
            yield acquired
        finally:
            if acquired:
                connection.execute(text("SELECT pg_advisory_unlock(:lock_id)"), params)
                connection.commit()


def _completed_payload(client: NhlClient, game_id: int, landing: dict[str, Any]) -> dict[str, Any]:
    try:
        stats = client.get_team_game_stats(game_id)
    except NhlClientError as exc:
        LOGGER.warning("NHL structured stats unavailable game_id=%s error=%s", game_id, exc)
        stats = []
    metrics = _structured_team_metrics(stats)
    return normalize_nhl_completed_game(
        landing,
        team_game_stats=stats,
        game_summary_html=None if "power_play" in metrics else _optional_report(client, game_id, "GS"),
        faceoff_summary_html=None if "fow" in metrics else _optional_report(client, game_id, "FS"),
    )


def _is_final(game: dict[str, Any]) -> bool:
    return (str(game.get("gameState") or "").upper() in FINAL_STATES
            and str(game.get("gameScheduleState") or "").upper() not in INACTIVE_SCHEDULE_STATES)


def verified_nhl_regular_results(game_model):
    return (
        game_model.provider_final.is_(True),
        game_model.scorebar_snapshot["_team_stats"]["complete"].as_boolean().is_(True),
        game_model.season_name.like("% Regular Season"),
    )


def _has_verified_stats(snapshot: dict[str, Any] | None) -> bool:
    return bool((snapshot or {}).get("_team_stats", {}).get("complete"))


def upsert_nhl_schedule(db: Session, target_date: dt.date, *, client: NhlClient | None = None) -> int:
    if client is None:
        with NhlClient() as owned_client:
            return upsert_nhl_schedule(db, target_date, client=owned_client)

    games = client.get_schedule_for_date(target_date)
    league_id = _league_id(db)
    for game in sorted(games, key=lambda item: int(item["id"])):
        _write_normalized_game(db, league_id, normalize_nhl_schedule_game(game))
    db.commit()
    return len(games)


def update_nhl_completed_games(db: Session, target_date: dt.date, *, client: NhlClient | None = None) -> int:
    if client is None:
        with NhlClient() as owned_client:
            return update_nhl_completed_games(db, target_date, client=owned_client)

    games = client.get_schedule_for_date(target_date)
    league_id = _league_id(db)
    verified = set(db.scalars(select(ChlGame.game_id).where(
        ChlGame.league_id == league_id,
        ChlGame.game_date == target_date,
        ChlGame.provider_final.is_(True),
        ChlGame.scorebar_snapshot["_team_stats"]["complete"].as_boolean().is_(True),
    )))
    db.commit()
    updated = 0
    for game in games:
        game_id = int(game["id"])
        if game_id in verified or not _is_final(game):
            continue
        try:
            landing = client.get_landing(game_id)
            normalized = _completed_payload(client, game_id, landing)
        except (NhlClientError, NhlIngestError) as exc:
            LOGGER.warning("NHL game remains pending game_id=%s error=%s", game_id, exc)
            continue
        _write_normalized_game(db, league_id, normalized)
        db.commit()
        if not normalized["stats_complete"]:
            LOGGER.warning("NHL final game has incomplete stats game_id=%s", game_id)
        updated += 1
    return updated


def run_nhl_history_backfill(
    db: Session,
    **options: Any,
) -> dict[str, Any]:
    if options.get("dry_run"):
        return _run_nhl_history_backfill(db, **options)
    with nhl_writer_lock(db) as acquired:
        if not acquired:
            raise NhlIngestError("Another NHL writer is already running against this database")
        return _run_nhl_history_backfill(db, **options)


def _run_nhl_history_backfill(
    db: Session,
    *,
    date_from: dt.date,
    date_to: dt.date,
    include_playoffs: bool = True,
    include_preseason: bool = False,
    resume_run_id: str | None = None,
    dry_run: bool = False,
    rps_limit: float | None = None,
) -> dict[str, Any]:
    if date_to < date_from:
        raise NhlIngestError("date_to must be on or after date_from")
    require_supported_league_code("nhl")
    league_id = _league_id(db)
    run_id: uuid.UUID | None = None
    run_row: ChlIngestRun | None = None
    if not dry_run:
        if resume_run_id:
            try:
                run_id = uuid.UUID(resume_run_id)
            except ValueError as exc:
                raise NhlIngestError("resume_run_id must be a valid UUID") from exc
            run_row = db.scalar(select(ChlIngestRun).where(ChlIngestRun.id == run_id, ChlIngestRun.league_id == league_id))
            if run_row is None or run_row.mode != "nhl_historical_backfill":
                raise NhlIngestError(f"NHL ingest run {resume_run_id} was not found")
        else:
            other_running = db.scalar(
                select(ChlIngestRun.id).where(ChlIngestRun.league_id == league_id, ChlIngestRun.status == "running")
            )
            if other_running:
                raise NhlIngestError(f"Another NHL ingest run is already running: {other_running}")
            run_id = uuid.uuid4()
            run_row = ChlIngestRun(
                id=run_id,
                league_id=league_id,
                status="running",
                mode="nhl_historical_backfill",
                started_at=dt.datetime.now(dt.UTC),
                selected_season_ids=[],
            )
            db.add(run_row)
        run_row.status = "running"
        run_row.completed_at = None
        run_row.error_text = None
        db.commit()

    scheduled = hydrated = incomplete = failed = schedule_failures = already_verified = 0
    existing_snapshots = dict(db.execute(select(ChlGame.game_id, ChlGame.scorebar_snapshot).where(
        ChlGame.league_id == league_id,
        ChlGame.game_date.between(date_from, date_to),
        ChlGame.home_goal_count.is_not(None),
        ChlGame.away_goal_count.is_not(None),
    )).all())
    if dry_run:
        db.rollback()
    else:
        db.commit()
    seen_game_ids: set[str] = set()
    client = NhlClient(requests_per_second=rps_limit)
    try:
        current = date_from
        while current <= date_to:
            try:
                games = client.get_schedule_for_date(current)
            except Exception as exc:  # noqa: BLE001
                schedule_failures += 1
                LOGGER.warning("NHL schedule request failed date=%s error=%s", current, exc)
                current += dt.timedelta(days=1)
                continue
            for game in games:
                game_id = str(game.get("id") or "")
                if not game_id or game_id in seen_game_ids:
                    continue
                seen_game_ids.add(game_id)
                season_id = str(game.get("season") or "") or None
                normalized_schedule: dict[str, Any] | None = None
                try:
                    game_type = _int(game.get("gameType")) or 2
                    if (game_type == 1 and not include_preseason) or (game_type == 3 and not include_playoffs):
                        continue
                    normalized_schedule = normalize_nhl_schedule_game(game)
                    if not _is_final(game):
                        if not dry_run:
                            _write_normalized_game(db, league_id, normalized_schedule)
                            db.commit()
                        scheduled += 1
                        continue

                    snapshot = existing_snapshots.get(int(game_id)) or {}
                    if not dry_run and _has_verified_stats(snapshot):
                        scheduled += 1
                        already_verified += 1
                        continue

                    # Historical results already in PostgreSQL have a GameCenter
                    # landing snapshot. Reuse it when repairing archived team stats.
                    if _is_final(snapshot) and str(snapshot.get("gameDate")) == current.isoformat():
                        landing = snapshot
                    else:
                        landing = client.get_landing(game_id)
                    normalized = _completed_payload(client, int(game_id), landing)
                    if not normalized["stats_complete"]:
                        incomplete += 1
                    if not dry_run:
                        _write_normalized_game(db, league_id, normalized)
                        if normalized["stats_complete"]:
                            _clear_failure(db, run_id=run_id, league_id=league_id, game_id=int(game_id), stage="hydrate")
                        else:
                            _record_failure(
                                db, run_id=run_id, league_id=league_id, game_id=int(game_id),
                                season_id=season_id, stage="hydrate",
                                error=NhlIngestError("Final game has incomplete NHL team stats"),
                            )
                        db.commit()
                    scheduled += 1
                    hydrated += 1
                except Exception as exc:  # noqa: BLE001
                    failed += 1
                    LOGGER.warning("NHL game hydration failed game_id=%s date=%s error=%s", game_id, current, exc)
                    if not dry_run:
                        # A database error aborts the active transaction; clear
                        # it before recording the retryable failure.
                        db.rollback()
                        if normalized_schedule is not None:
                            _write_normalized_game(db, league_id, normalized_schedule)
                        _record_failure(
                            db,
                            run_id=run_id,
                            league_id=league_id,
                            game_id=int(game_id),
                            season_id=season_id,
                            stage="hydrate",
                            error=exc,
                        )
                        db.commit()
            if (current - date_from).days % 7 == 6 or current == date_to:
                LOGGER.info("NHL backfill reached %s hydrated=%s already_verified=%s incomplete=%s failed=%s",
                            current, hydrated, already_verified, incomplete, failed)
            current += dt.timedelta(days=1)
    except BaseException as exc:
        db.rollback()
        if run_row is not None:
            run_row.status = "failed"
            run_row.error_text = str(exc)[:4000]
            run_row.completed_at = dt.datetime.now(dt.UTC)
            db.commit()
        raise
    finally:
        client.close()

    result = {
        "league_code": "nhl",
        "date_from": date_from.isoformat(),
        "date_to": date_to.isoformat(),
        "scheduled_games": scheduled,
        "hydrated_games": hydrated,
        "incomplete_stat_games": incomplete,
        "already_verified_games": already_verified,
        "failed_games": failed,
        "schedule_failures": schedule_failures,
        "dry_run": dry_run,
    }
    if run_row is not None:
        run_row.status = "completed" if not failed and not schedule_failures and not incomplete else "completed_with_failures"
        run_row.completed_at = dt.datetime.now(dt.UTC)
        run_row.counts_json = result
        db.commit()
        result["run_id"] = str(run_id)
    return result
