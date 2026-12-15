from __future__ import annotations

import datetime as dt
import math
from collections import defaultdict
from typing import Any

from sqlalchemy import and_, asc, case, desc, func, or_, select
from sqlalchemy.orm import Session, aliased

from db.models import ChlGame, ChlPredictionRecord, ChlTeam
from services.data_backend import CHL_LEAGUES, DataBackendError, require_supported_league_code
from services.game_resolution import is_game_final, resolution_state
from services.league_time import league_today as _shared_league_today
from services.predictor import get_model_status

SUPPORTED_LEAGUES = [
    {
        "code": code,
        "name": str(cfg["name"]),
        "sport": str(cfg["sport"]),
        "active": bool(cfg.get("active", True)),
        "timezone": str(cfg.get("timezone") or "UTC"),
    }
    for code, cfg in sorted(CHL_LEAGUES.items(), key=lambda item: int(item[1]["id"]))
]

FIFTY_BY_FIFTY_LOGO_PROVIDER_IDS = {201, 204, 208, 213, 222, 277}
VALID_SORTS = {"prediction_date_desc", "prediction_date_asc", "game_date_desc", "game_date_asc"}
VALID_RESULTS = {"all", "correct", "incorrect", "pending"}
VALID_RESOLVED_RESULTS = {"all", "correct", "incorrect"}


class LeagueServiceError(RuntimeError):
    pass


class UnknownLeagueError(LeagueServiceError):
    pass


class DailyReportNotFoundError(LeagueServiceError):
    pass


class GameNotFoundError(LeagueServiceError):
    pass


class TeamNotFoundError(LeagueServiceError):
    pass


def _ensure_league(league_code: str) -> str:
    try:
        return require_supported_league_code(league_code)
    except DataBackendError as exc:
        raise UnknownLeagueError(str(exc)) from exc


def _league_id_for_code(league_code: str) -> int:
    cfg = CHL_LEAGUES.get(league_code)
    if not cfg:
        raise UnknownLeagueError(f"Unsupported league: {league_code}")
    return int(cfg["id"])


def _league_code_for_id(league_id: int) -> str:
    for code, cfg in CHL_LEAGUES.items():
        if int(cfg["id"]) == int(league_id):
            return code
    raise UnknownLeagueError(f"Unsupported league id: {league_id}")


def _active_model_version(league_code: str) -> str | None:
    """Return the model version the UI/API should expose for this league."""

    status = get_model_status(league_code=league_code)
    version = status.get("model_version") if status.get("active") else None
    return str(version) if version else None


def default_logo_url_for_provider(provider_team_id: int, league_code: str = "whl") -> str:
    normalized_league = _ensure_league(league_code)
    if normalized_league == "whl" and provider_team_id in FIFTY_BY_FIFTY_LOGO_PROVIDER_IDS:
        return f"https://assets.leaguestat.com/{normalized_league}/logos/50x50/{provider_team_id}.png"
    return f"https://assets.leaguestat.com/{normalized_league}/logos/{provider_team_id}.png"


def _serialize_team(
    team: ChlTeam | None,
    league_code: str,
    fallback_provider_id: int | None = None,
    fallback_name: str | None = None,
) -> dict[str, Any]:
    provider_id = team.hockeytech_id if team is not None else int(fallback_provider_id or 0)
    logo_url = team.logo_url if (team and team.logo_url) else (default_logo_url_for_provider(provider_id, league_code=league_code) if provider_id else None)

    return {
        "db_team_id": int(team.id) if team is not None else 0,
        "provider_team_id": provider_id,
        "name": team.name if team is not None else (fallback_name or "Unknown Team"),
        "city": team.city if team is not None else None,
        "conference": team.conference if team is not None else None,
        "division": team.division if team is not None else None,
        "logo_url": logo_url,
        "active": bool(team.active) if team is not None else True,
    }


def _to_float(value: Any) -> float | None:
    return float(value) if value is not None else None


def _canonical_prediction_fields(
    record: ChlPredictionRecord,
    home_team: ChlTeam | None,
    away_team: ChlTeam | None,
) -> dict[str, Any]:
    """Normalize the ensemble prediction, including legacy rows."""

    raw_ensemble = (record.raw_model_outputs or {}).get("ensemble") or {}
    home_probability = _to_float(
        getattr(record, "ensemble_home_team_probability", None)
        if getattr(record, "ensemble_home_team_probability", None) is not None
        else raw_ensemble.get("home_team_prob", record.home_team_probability)
    )
    away_probability = _to_float(
        getattr(record, "ensemble_away_team_probability", None)
        if getattr(record, "ensemble_away_team_probability", None) is not None
        else raw_ensemble.get("away_team_prob", record.away_team_probability)
    )

    predicted_id = getattr(record, "ensemble_predicted_winner_id", None)
    if predicted_id is None and home_probability is not None and away_probability is not None:
        predicted_id = home_team.id if home_team and home_probability >= away_probability else away_team.id if away_team else None
    actual_id = getattr(record, "ensemble_actual_winner_id", None) or record.actual_winner_id
    ensemble_correct = getattr(record, "ensemble_correct", None)
    if ensemble_correct is None and actual_id is not None and predicted_id is not None:
        ensemble_correct = int(predicted_id) == int(actual_id)

    predicted_team = None
    if predicted_id is not None:
        if home_team is not None and int(predicted_id) == int(home_team.id):
            predicted_team = home_team
        elif away_team is not None and int(predicted_id) == int(away_team.id):
            predicted_team = away_team
    actual_team = None
    if actual_id is not None:
        if home_team is not None and int(actual_id) == int(home_team.id):
            actual_team = home_team
        elif away_team is not None and int(actual_id) == int(away_team.id):
            actual_team = away_team

    return {
        "home_team_probability": home_probability,
        "away_team_probability": away_probability,
        "predicted_winner_db_team_id": int(predicted_id) if predicted_id is not None else None,
        "predicted_winner_provider_team_id": int(predicted_team.hockeytech_id) if predicted_team else None,
        "predicted_winner_name": predicted_team.name if predicted_team else None,
        "actual_winner_db_team_id": int(actual_id) if actual_id is not None else None,
        "actual_winner_provider_team_id": int(actual_team.hockeytech_id) if actual_team else None,
        "actual_winner_name": actual_team.name if actual_team else None,
        "correct": ensemble_correct,
    }


def _prediction_datetime_bounds(
    prediction_date_from: dt.date | None,
    prediction_date_to: dt.date | None,
) -> tuple[dt.datetime | None, dt.datetime | None]:
    start = dt.datetime.combine(prediction_date_from, dt.time.min) if prediction_date_from else None
    end = dt.datetime.combine(prediction_date_to, dt.time.max) if prediction_date_to else None
    return start, end


def _league_today(league_code: str, now_utc: dt.datetime | None = None) -> dt.date:
    normalized = _ensure_league(league_code)
    return _shared_league_today(normalized, now_utc=now_utc)


def _game_date_value(item: dict[str, Any]) -> dt.date | None:
    game_date = item.get("game_date")
    if isinstance(game_date, dt.date):
        return game_date

    scheduled_time = item.get("scheduled_time_utc")
    if isinstance(scheduled_time, dt.datetime):
        return scheduled_time.date()

    return None


def _scheduled_time_value(item: dict[str, Any]) -> dt.datetime:
    scheduled_time = item.get("scheduled_time_utc")
    if isinstance(scheduled_time, dt.datetime):
        return scheduled_time
    return dt.datetime.max


def _is_resolved(item: dict[str, Any]) -> bool:
    return bool(item.get("is_final")) and item.get("consensus_correct") is not None


def _is_upcoming(item: dict[str, Any], as_of_date: dt.date) -> bool:
    if _is_resolved(item):
        return False
    game_date = _game_date_value(item)
    return game_date is not None and game_date >= as_of_date


def _sort_for_upcoming(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        items,
        key=lambda row: (
            _game_date_value(row) or dt.date.max,
            _scheduled_time_value(row),
            int(row["game_id"]),
        ),
    )


def _paginate_items(items: list[dict[str, Any]], *, limit: int, offset: int) -> tuple[list[dict[str, Any]], int, bool]:
    total = len(items)
    paged_items = items[offset : offset + limit]
    has_more = (offset + limit) < total
    return paged_items, total, has_more


def _build_prediction_page(items: list[dict[str, Any]], *, limit: int, offset: int) -> dict[str, Any]:
    paged_items, total, has_more = _paginate_items(items, limit=limit, offset=offset)
    return {
        "items": paged_items,
        "total": total,
        "limit": limit,
        "offset": offset,
        "has_more": has_more,
    }


def list_supported_leagues() -> list[dict[str, Any]]:
    return [dict(league) for league in SUPPORTED_LEAGUES]


def list_league_teams(
    db: Session,
    league_code: str,
    active_only: bool = True,
) -> list[dict[str, Any]]:
    normalized_league = _ensure_league(league_code)
    league_id = _league_id_for_code(normalized_league)

    stmt = select(ChlTeam).where(ChlTeam.league_id == league_id).order_by(ChlTeam.name.asc())
    if active_only:
        stmt = stmt.where(ChlTeam.active.is_(True))

    teams = db.scalars(stmt).all()
    return [_serialize_team(team, league_code=normalized_league) for team in teams]


def _empty_team_performance_stats() -> dict[str, Any]:
    return {
        "games_with_predictions": 0,
        "resolved_games": 0,
        "pending_games": 0,
        "correct_predictions": 0,
        "accuracy_pct": None,
        "actual_wins": 0,
        "actual_losses": 0,
        "predicted_wins": 0,
        "predicted_losses": 0,
        "pending_predicted_wins": 0,
        "pending_predicted_losses": 0,
        "total_predicted_wins": 0,
        "total_predicted_losses": 0,
        "win_delta": 0,
    }


def _finalize_team_performance_stats(stats: dict[str, Any]) -> dict[str, Any]:
    resolved_games = int(stats["resolved_games"])
    games_with_predictions = int(stats["games_with_predictions"])
    correct_predictions = int(stats["correct_predictions"])
    actual_wins = int(stats["actual_wins"])
    predicted_wins = int(stats["predicted_wins"])
    pending_predicted_wins = int(stats["pending_predicted_wins"])
    pending_predicted_losses = int(stats["pending_predicted_losses"])

    stats["pending_games"] = max(0, games_with_predictions - resolved_games)
    stats["accuracy_pct"] = round((correct_predictions / resolved_games) * 100.0, 2) if resolved_games > 0 else None
    stats["total_predicted_wins"] = predicted_wins + pending_predicted_wins
    stats["total_predicted_losses"] = int(stats["predicted_losses"]) + pending_predicted_losses
    stats["win_delta"] = predicted_wins - actual_wins
    return stats


def _query_consensus_prediction_rows(
    db: Session,
    *,
    league_id: int,
    game_date_from: dt.date | None,
    game_date_to: dt.date | None,
    team_db_id: int | None = None,
) -> list[dict[str, Any]]:
    priority_expr = case(
        (ChlPredictionRecord.k_value == 15, 0),
        else_=1,
    )
    row_rank = func.row_number().over(
        partition_by=(ChlPredictionRecord.league_id, ChlPredictionRecord.game_id),
        order_by=(
            priority_expr.asc(),
            ChlPredictionRecord.k_value.desc(),
            ChlPredictionRecord.prediction_date.desc().nullslast(),
            ChlPredictionRecord.id.desc(),
        ),
    )

    ranked_stmt = (
        select(
            ChlPredictionRecord.game_id.label("game_id"),
            ChlPredictionRecord.home_team_id.label("home_team_id"),
            ChlPredictionRecord.away_team_id.label("away_team_id"),
            func.coalesce(
                ChlPredictionRecord.ensemble_predicted_winner_id,
                ChlPredictionRecord.predicted_winner_id,
            ).label("predicted_winner_id"),
            func.coalesce(
                ChlPredictionRecord.ensemble_actual_winner_id,
                ChlPredictionRecord.actual_winner_id,
            ).label("actual_winner_id"),
            func.coalesce(ChlPredictionRecord.ensemble_correct, ChlPredictionRecord.correct).label("correct"),
            ChlGame.status.label("game_status"),
            ChlGame.period.label("game_period"),
            ChlGame.home_goal_count.label("home_score"),
            ChlGame.away_goal_count.label("away_score"),
            ChlGame.provider_final.label("provider_final"),
            ChlGame.provider_pending_final.label("provider_pending_final"),
            row_rank.label("row_rank"),
        )
        .join(
            ChlGame,
            and_(
                ChlGame.league_id == ChlPredictionRecord.league_id,
                ChlGame.game_id == ChlPredictionRecord.game_id,
            ),
        )
        .where(ChlPredictionRecord.league_id == league_id)
        .where(ChlGame.game_date.is_not(None))
    )

    active_version = _active_model_version(_league_code_for_id(league_id))
    if active_version:
        ranked_stmt = ranked_stmt.where(ChlPredictionRecord.model_version == active_version)

    if game_date_from is not None:
        ranked_stmt = ranked_stmt.where(ChlGame.game_date >= game_date_from)
    if game_date_to is not None:
        ranked_stmt = ranked_stmt.where(ChlGame.game_date <= game_date_to)
    if team_db_id is not None:
        ranked_stmt = ranked_stmt.where(
            or_(
                ChlPredictionRecord.home_team_id == team_db_id,
                ChlPredictionRecord.away_team_id == team_db_id,
            )
        )

    ranked_subquery = ranked_stmt.subquery("ranked_predictions")
    consensus_stmt = select(
        ranked_subquery.c.game_id,
        ranked_subquery.c.home_team_id,
        ranked_subquery.c.away_team_id,
        ranked_subquery.c.predicted_winner_id,
        ranked_subquery.c.actual_winner_id,
        ranked_subquery.c.correct,
        ranked_subquery.c.game_status,
        ranked_subquery.c.game_period,
        ranked_subquery.c.home_score,
        ranked_subquery.c.away_score,
        ranked_subquery.c.provider_final,
        ranked_subquery.c.provider_pending_final,
    ).where(ranked_subquery.c.row_rank == 1)

    rows = db.execute(consensus_stmt).mappings().all()
    normalized_rows: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        if not is_game_final(
            status=item.get("game_status"),
            period=item.get("game_period"),
            provider_final=item.get("provider_final"),
            provider_pending_final=item.get("provider_pending_final"),
            home_score=item.get("home_score"),
            away_score=item.get("away_score"),
        ):
            item["actual_winner_id"] = None
            item["correct"] = None
        normalized_rows.append(item)
    return normalized_rows


def _build_team_performance_items(
    *,
    teams: list[ChlTeam],
    league_code: str,
    consensus_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    team_by_id = {int(team.id): team for team in teams}
    stats_by_team_id = {int(team.id): _empty_team_performance_stats() for team in teams}

    for row in consensus_rows:
        home_team_id = int(row["home_team_id"]) if row["home_team_id"] is not None else None
        away_team_id = int(row["away_team_id"]) if row["away_team_id"] is not None else None
        correct = row.get("correct")
        predicted_winner_id = int(row["predicted_winner_id"]) if row["predicted_winner_id"] is not None else None
        actual_winner_id = int(row["actual_winner_id"]) if row["actual_winner_id"] is not None else None

        for team_id in (home_team_id, away_team_id):
            if team_id is None:
                continue
            stats = stats_by_team_id.get(team_id)
            if stats is None:
                continue

            stats["games_with_predictions"] += 1

            if correct is None:
                if predicted_winner_id is not None:
                    if predicted_winner_id == team_id:
                        stats["pending_predicted_wins"] += 1
                    else:
                        stats["pending_predicted_losses"] += 1
                continue

            stats["resolved_games"] += 1
            if correct is True:
                stats["correct_predictions"] += 1

            if actual_winner_id is not None:
                if actual_winner_id == team_id:
                    stats["actual_wins"] += 1
                else:
                    stats["actual_losses"] += 1

            if predicted_winner_id is not None:
                if predicted_winner_id == team_id:
                    stats["predicted_wins"] += 1
                else:
                    stats["predicted_losses"] += 1

    items: list[dict[str, Any]] = []
    for team in teams:
        team_id = int(team.id)
        finalized_stats = _finalize_team_performance_stats(stats_by_team_id.get(team_id, _empty_team_performance_stats()))
        items.append(
            {
                "team": _serialize_team(team_by_id[team_id], league_code=league_code),
                "stats": finalized_stats,
            }
        )

    return items


def list_team_performance(
    db: Session,
    league_code: str,
    *,
    date_from: dt.date | None,
    date_to: dt.date | None,
    active_only: bool = True,
) -> dict[str, Any]:
    normalized_league = _ensure_league(league_code)
    league_id = _league_id_for_code(normalized_league)

    if date_from is not None and date_to is not None and date_from > date_to:
        raise ValueError("date_from cannot be after date_to.")

    teams_stmt = select(ChlTeam).where(ChlTeam.league_id == league_id).order_by(ChlTeam.name.asc())
    if active_only:
        teams_stmt = teams_stmt.where(ChlTeam.active.is_(True))
    teams = db.scalars(teams_stmt).all()

    consensus_rows = _query_consensus_prediction_rows(
        db,
        league_id=league_id,
        game_date_from=date_from,
        game_date_to=date_to,
        team_db_id=None,
    )
    items = _build_team_performance_items(
        teams=teams,
        league_code=normalized_league,
        consensus_rows=consensus_rows,
    )

    return {
        "league_code": normalized_league,
        "date_from": date_from,
        "date_to": date_to,
        "items": items,
    }


def get_team_performance(
    db: Session,
    league_code: str,
    *,
    team_provider_id: int,
    date_from: dt.date | None,
    date_to: dt.date | None,
) -> dict[str, Any]:
    normalized_league = _ensure_league(league_code)
    league_id = _league_id_for_code(normalized_league)

    if date_from is not None and date_to is not None and date_from > date_to:
        raise ValueError("date_from cannot be after date_to.")

    team = db.scalar(
        select(ChlTeam).where(
            ChlTeam.league_id == league_id,
            ChlTeam.hockeytech_id == team_provider_id,
        )
    )
    if team is None:
        raise TeamNotFoundError(f"Team not found for provider_team_id={team_provider_id}")

    consensus_rows = _query_consensus_prediction_rows(
        db,
        league_id=league_id,
        game_date_from=date_from,
        game_date_to=date_to,
        team_db_id=int(team.id),
    )
    items = _build_team_performance_items(
        teams=[team],
        league_code=normalized_league,
        consensus_rows=consensus_rows,
    )

    return {
        "league_code": normalized_league,
        "date_from": date_from,
        "date_to": date_to,
        "item": items[0],
    }


def _query_prediction_rows(
    db: Session,
    league_code: str,
    *,
    prediction_date_from: dt.date | None,
    prediction_date_to: dt.date | None,
    game_date_from: dt.date | None,
    game_date_to: dt.date | None,
    team_provider_id: int | None,
) -> list[tuple[ChlPredictionRecord, ChlGame | None, ChlTeam | None, ChlTeam | None, ChlTeam | None, ChlTeam | None]]:
    normalized_league = _ensure_league(league_code)
    league_id = _league_id_for_code(normalized_league)

    home_team = aliased(ChlTeam)
    away_team = aliased(ChlTeam)
    predicted_team = aliased(ChlTeam)
    actual_team = aliased(ChlTeam)

    stmt = (
        select(
            ChlPredictionRecord,
            ChlGame,
            home_team,
            away_team,
            predicted_team,
            actual_team,
        )
        .join(
            ChlGame,
            and_(
                ChlGame.game_id == ChlPredictionRecord.game_id,
                ChlGame.league_id == ChlPredictionRecord.league_id,
            ),
            isouter=True,
        )
        .join(home_team, home_team.id == ChlPredictionRecord.home_team_id)
        .join(away_team, away_team.id == ChlPredictionRecord.away_team_id)
        .join(predicted_team, predicted_team.id == ChlPredictionRecord.predicted_winner_id, isouter=True)
        .join(actual_team, actual_team.id == ChlPredictionRecord.actual_winner_id, isouter=True)
        .where(ChlPredictionRecord.league_id == league_id)
    )

    active_version = _active_model_version(league_code)
    if active_version:
        stmt = stmt.where(ChlPredictionRecord.model_version == active_version)

    prediction_start, prediction_end = _prediction_datetime_bounds(prediction_date_from, prediction_date_to)
    if prediction_start:
        stmt = stmt.where(ChlPredictionRecord.prediction_date >= prediction_start)
    if prediction_end:
        stmt = stmt.where(ChlPredictionRecord.prediction_date <= prediction_end)

    if game_date_from:
        stmt = stmt.where(ChlGame.game_date >= game_date_from)
    if game_date_to:
        stmt = stmt.where(ChlGame.game_date <= game_date_to)

    if team_provider_id is not None:
        stmt = stmt.where(
            or_(
                home_team.hockeytech_id == team_provider_id,
                away_team.hockeytech_id == team_provider_id,
            )
        )

    stmt = stmt.order_by(desc(ChlPredictionRecord.prediction_date), desc(ChlPredictionRecord.id))
    return db.execute(stmt).all()


def _choose_consensus_prediction(predictions_by_k: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not predictions_by_k:
        return None

    for prediction in predictions_by_k:
        if prediction["k_value"] == 15:
            return prediction

    return max(predictions_by_k, key=lambda row: row["k_value"])


def _aggregate_predicted_games(
    rows: list[tuple[ChlPredictionRecord, ChlGame | None, ChlTeam | None, ChlTeam | None, ChlTeam | None, ChlTeam | None]],
    league_code: str,
) -> list[dict[str, Any]]:
    aggregated: dict[int, dict[str, Any]] = {}

    for record, game, home_team, away_team, predicted_team, actual_team in rows:
        canonical = _canonical_prediction_fields(record, home_team, away_team)
        key = int(record.game_id)
        item = aggregated.get(key)
        if item is None:
            home_score = game.home_goal_count if game else None
            away_score = game.away_goal_count if game else None
            item = {
                "league_code": league_code,
                "game_id": key,
                "game_date": game.game_date if game else None,
                "prediction_timestamp": record.prediction_date,
                "prediction_date": record.prediction_date.date() if record.prediction_date else None,
                "status": game.status if game else None,
                "period": game.period if game else None,
                "provider_final": getattr(game, "provider_final", None) if game else None,
                "provider_pending_final": getattr(game, "provider_pending_final", None) if game else None,
                "resolution_state": resolution_state(
                    status=game.status if game else None,
                    period=game.period if game else None,
                    provider_final=getattr(game, "provider_final", None) if game else None,
                    provider_pending_final=getattr(game, "provider_pending_final", None) if game else None,
                    home_score=home_score,
                    away_score=away_score,
                ),
                "is_final": False,
                "venue": game.venue if game else None,
                "scheduled_time_utc": game.scheduled_time_utc if game else None,
                "final_score": {"home": home_score, "away": away_score},
                "home_team": _serialize_team(home_team, league_code=league_code),
                "away_team": _serialize_team(away_team, league_code=league_code),
                "predictions_by_k": [],
                "predictions_count": 0,
                "consensus_k_value": None,
                "consensus_predicted_winner_db_team_id": None,
                "consensus_predicted_winner_provider_team_id": None,
                "consensus_predicted_winner_name": None,
                "consensus_home_probability": None,
                "consensus_away_probability": None,
                "consensus_correct": None,
                "resolved_games_count": 0,
                "correct_games_count": 0,
                "resolved_predictions_count": 0,
                "correct_predictions_count": 0,
                # Backward-compatible aliases (now game-level to avoid confusing summaries).
                "resolved_count": 0,
                "correct_count": 0,
            }
            aggregated[key] = item

        item_is_final = item["resolution_state"] == "final"
        item["predictions_by_k"].append(
            {
                "k_value": int(record.k_value),
                "home_team_probability": _to_float(record.home_team_probability),
                "away_team_probability": _to_float(record.away_team_probability),
                "predicted_winner_db_team_id": int(predicted_team.id) if predicted_team else None,
                "predicted_winner_provider_team_id": int(predicted_team.hockeytech_id) if predicted_team else None,
                "predicted_winner_name": predicted_team.name if predicted_team else None,
                "actual_winner_db_team_id": int(actual_team.id) if actual_team and item_is_final else None,
                "actual_winner_provider_team_id": int(actual_team.hockeytech_id) if actual_team and item_is_final else None,
                "actual_winner_name": actual_team.name if actual_team and item_is_final else None,
                "correct": record.correct if item_is_final else None,
                "ensemble_home_team_probability": canonical["home_team_probability"],
                "ensemble_away_team_probability": canonical["away_team_probability"],
                "ensemble_predicted_winner_db_team_id": canonical["predicted_winner_db_team_id"],
                "ensemble_predicted_winner_provider_team_id": canonical["predicted_winner_provider_team_id"],
                "ensemble_predicted_winner_name": canonical["predicted_winner_name"],
                "ensemble_actual_winner_db_team_id": canonical["actual_winner_db_team_id"] if item_is_final else None,
                "ensemble_actual_winner_provider_team_id": canonical["actual_winner_provider_team_id"] if item_is_final else None,
                "ensemble_actual_winner_name": canonical["actual_winner_name"] if item_is_final else None,
                "ensemble_correct": canonical["correct"] if item_is_final else None,
                "model_version": record.model_version,
                "model_family": record.model_family,
                "raw_model_outputs": record.raw_model_outputs,
            }
        )
        item["predictions_count"] += 1

        if item_is_final and record.correct is not None:
            item["resolved_predictions_count"] += 1
            if record.correct:
                item["correct_predictions_count"] += 1

        if item["prediction_timestamp"] is None and record.prediction_date is not None:
            item["prediction_timestamp"] = record.prediction_date
            item["prediction_date"] = record.prediction_date.date()

    items = list(aggregated.values())

    for item in items:
        item["predictions_by_k"].sort(key=lambda row: row["k_value"])
        consensus = _choose_consensus_prediction(item["predictions_by_k"])
        item["is_final"] = item["resolution_state"] == "final"
        if consensus:
            item["consensus_k_value"] = consensus["k_value"]
            item["consensus_predicted_winner_db_team_id"] = consensus["ensemble_predicted_winner_db_team_id"]
            item["consensus_predicted_winner_provider_team_id"] = consensus["ensemble_predicted_winner_provider_team_id"]
            item["consensus_predicted_winner_name"] = consensus["ensemble_predicted_winner_name"]
            item["consensus_home_probability"] = consensus["ensemble_home_team_probability"]
            item["consensus_away_probability"] = consensus["ensemble_away_team_probability"]
            item["consensus_correct"] = consensus["ensemble_correct"] if item["is_final"] else None
            if not item["is_final"]:
                item["consensus_actual_winner_db_team_id"] = None
                item["consensus_actual_winner_provider_team_id"] = None
                item["consensus_actual_winner_name"] = None

        item["resolved_games_count"] = 1 if item["is_final"] and item["consensus_correct"] is not None else 0
        item["correct_games_count"] = 1 if item["is_final"] and item["consensus_correct"] is True else 0
        item["resolved_count"] = item["resolved_games_count"]
        item["correct_count"] = item["correct_games_count"]

    return items


def _apply_prediction_detail_options(
    items: list[dict[str, Any]],
    *,
    include_k_breakdown: bool,
    include_raw_model_outputs: bool,
) -> list[dict[str, Any]]:
    if include_k_breakdown and include_raw_model_outputs:
        return items

    shaped: list[dict[str, Any]] = []
    for item in items:
        row = dict(item)
        if include_k_breakdown:
            predictions = []
            for prediction in row.get("predictions_by_k") or []:
                next_prediction = dict(prediction)
                if not include_raw_model_outputs:
                    next_prediction["raw_model_outputs"] = None
                predictions.append(next_prediction)
            row["predictions_by_k"] = predictions
        else:
            row["predictions_by_k"] = []
        shaped.append(row)
    return shaped


def _apply_result_filter(items: list[dict[str, Any]], result: str) -> list[dict[str, Any]]:
    if result not in VALID_RESULTS:
        raise ValueError(f"Unsupported result filter: {result}")

    if result == "all":
        return items

    if result == "correct":
        return [item for item in items if item["consensus_correct"] is True]

    if result == "incorrect":
        return [item for item in items if item["consensus_correct"] is False]

    return [item for item in items if item["consensus_correct"] is None]


def _sort_predicted_games(items: list[dict[str, Any]], sort: str) -> list[dict[str, Any]]:
    if sort not in VALID_SORTS:
        raise ValueError(f"Unsupported sort: {sort}")

    if sort == "prediction_date_asc":
        return sorted(
            items,
            key=lambda row: (row["prediction_timestamp"] or dt.datetime.min, row["game_id"]),
        )

    if sort == "prediction_date_desc":
        return sorted(
            items,
            key=lambda row: (row["prediction_timestamp"] or dt.datetime.min, row["game_id"]),
            reverse=True,
        )

    if sort == "game_date_asc":
        return sorted(
            items,
            key=lambda row: (row["game_date"] or dt.date.min, row["game_id"]),
        )

    return sorted(
        items,
        key=lambda row: (row["game_date"] or dt.date.min, row["game_id"]),
        reverse=True,
    )


def list_predicted_games(
    db: Session,
    league_code: str,
    *,
    prediction_date_from: dt.date | None,
    prediction_date_to: dt.date | None,
    game_date_from: dt.date | None,
    game_date_to: dt.date | None,
    team_provider_id: int | None,
    result: str,
    limit: int,
    offset: int,
    sort: str,
    include_k_breakdown: bool = False,
    include_raw_model_outputs: bool = False,
) -> list[dict[str, Any]]:
    normalized_league = _ensure_league(league_code)

    rows = _query_prediction_rows(
        db,
        normalized_league,
        prediction_date_from=prediction_date_from,
        prediction_date_to=prediction_date_to,
        game_date_from=game_date_from,
        game_date_to=game_date_to,
        team_provider_id=team_provider_id,
    )

    items = _aggregate_predicted_games(rows, league_code=normalized_league)
    items = _apply_result_filter(items, result=result)
    items = _sort_predicted_games(items, sort=sort)

    items = items[offset : offset + limit]
    return _apply_prediction_detail_options(
        items,
        include_k_breakdown=include_k_breakdown,
        include_raw_model_outputs=include_k_breakdown and include_raw_model_outputs,
    )


def _game_with_teams_query():
    home_team_alias = aliased(ChlTeam)
    away_team_alias = aliased(ChlTeam)
    return (
        select(ChlGame, home_team_alias, away_team_alias)
        .join(
            home_team_alias,
            and_(
                home_team_alias.league_id == ChlGame.league_id,
                home_team_alias.hockeytech_id == ChlGame.home_team_id,
            ),
            isouter=True,
        )
        .join(
            away_team_alias,
            and_(
                away_team_alias.league_id == ChlGame.league_id,
                away_team_alias.hockeytech_id == ChlGame.away_team_id,
            ),
            isouter=True,
        )
    )


def _serialize_game_fields(
    game: ChlGame, home_team: ChlTeam | None, away_team: ChlTeam | None, league_code: str
) -> dict[str, Any]:
    game_resolution_state = resolution_state(
        status=game.status,
        period=game.period,
        provider_final=getattr(game, "provider_final", None),
        provider_pending_final=getattr(game, "provider_pending_final", None),
        home_score=game.home_goal_count,
        away_score=game.away_goal_count,
    )
    game_is_final = game_resolution_state == "final"

    return {
        "league_code": league_code,
        "game_id": int(game.game_id),
        "game_date": game.game_date,
        "status": game.status,
        "provider_final": getattr(game, "provider_final", None),
        "provider_pending_final": getattr(game, "provider_pending_final", None),
        "resolution_state": game_resolution_state,
        "is_final": game_is_final,
        "venue": game.venue,
        "scheduled_time_utc": game.scheduled_time_utc,
        "period": game.period,
        "final_score": {
            "home": game.home_goal_count,
            "away": game.away_goal_count,
        },
        "home_team": _serialize_team(
            home_team,
            league_code=league_code,
            fallback_provider_id=game.home_team_id,
            fallback_name=game.home_team,
        ),
        "away_team": _serialize_team(
            away_team,
            league_code=league_code,
            fallback_provider_id=game.away_team_id,
            fallback_name=game.away_team,
        ),
    }


def _nhl_next_slate(db: Session, as_of_date: dt.date, team_provider_id: int | None) -> list[dict[str, Any]]:
    conditions = [
        ChlGame.league_id == _league_id_for_code("nhl"),
        ChlGame.game_date >= as_of_date,
        ChlGame.provider_final.is_not(True),
        ChlGame.status.in_(("Scheduled", "Pre-game", "Live", "Awaiting final")),
    ]
    if team_provider_id is not None:
        conditions.append(or_(ChlGame.home_team_id == team_provider_id, ChlGame.away_team_id == team_provider_id))
    first_date = select(func.min(ChlGame.game_date)).where(*conditions).scalar_subquery()
    rows = db.execute(_game_with_teams_query().where(*conditions, ChlGame.game_date == first_date)).all()
    return [
        {
            **_serialize_game_fields(game, home_team, away_team, "nhl"),
            "prediction_timestamp": None,
            "prediction_date": None,
            "predictions_by_k": [],
            "consensus_k_value": None,
            "consensus_predicted_winner_db_team_id": None,
            "consensus_predicted_winner_provider_team_id": None,
            "consensus_predicted_winner_name": None,
            "consensus_correct": None,
            "resolved_count": 0,
            "correct_count": 0,
        }
        for game, home_team, away_team in rows
    ]


def get_next_predicted_slate(
    db: Session,
    league_code: str,
    *,
    as_of_date: dt.date | None,
    team_provider_id: int | None,
    include_k_breakdown: bool = False,
    include_raw_model_outputs: bool = False,
) -> dict[str, Any]:
    normalized_league = _ensure_league(league_code)
    effective_as_of = as_of_date or _league_today(normalized_league)

    scheduled = _nhl_next_slate(db, effective_as_of, team_provider_id) if normalized_league == "nhl" else []
    slate_date = scheduled[0]["game_date"] if scheduled else None
    rows = _query_prediction_rows(
        db,
        normalized_league,
        prediction_date_from=None,
        prediction_date_to=None,
        game_date_from=slate_date or effective_as_of,
        game_date_to=slate_date,
        team_provider_id=team_provider_id,
    )
    items = _aggregate_predicted_games(rows, league_code=normalized_league)
    if scheduled:
        predictions = {item["game_id"]: item for item in items}
        upcoming_items = _sort_for_upcoming([predictions.get(item["game_id"], item) for item in scheduled])
    else:
        upcoming_items = _sort_for_upcoming([item for item in items if _is_upcoming(item, effective_as_of)])

    if not upcoming_items:
        return {
            "league_code": normalized_league,
            "as_of_date": effective_as_of,
            "target_game_date": None,
            "games_count": 0,
            "predictions_count": 0,
            "games": [],
        }

    target_game_date = _game_date_value(upcoming_items[0])
    target_games = [item for item in upcoming_items if _game_date_value(item) == target_game_date]
    predictions_count = sum(len(item.get("predictions_by_k") or []) for item in target_games)

    return {
        "league_code": normalized_league,
        "as_of_date": effective_as_of,
        "target_game_date": target_game_date,
        "games_count": len(target_games),
        "predictions_count": predictions_count,
        "games": _apply_prediction_detail_options(
            target_games,
            include_k_breakdown=include_k_breakdown,
            include_raw_model_outputs=include_k_breakdown and include_raw_model_outputs,
        ),
    }


def list_upcoming_predictions(
    db: Session,
    league_code: str,
    *,
    as_of_date: dt.date | None,
    game_date_from: dt.date | None,
    game_date_to: dt.date | None,
    team_provider_id: int | None,
    limit: int,
    offset: int,
    include_k_breakdown: bool = False,
    include_raw_model_outputs: bool = False,
) -> dict[str, Any]:
    normalized_league = _ensure_league(league_code)
    effective_as_of = as_of_date or _league_today(normalized_league)
    effective_game_date_from = game_date_from or effective_as_of

    rows = _query_prediction_rows(
        db,
        normalized_league,
        prediction_date_from=None,
        prediction_date_to=None,
        game_date_from=effective_game_date_from,
        game_date_to=game_date_to,
        team_provider_id=team_provider_id,
    )
    items = _aggregate_predicted_games(rows, league_code=normalized_league)
    filtered = _sort_for_upcoming([item for item in items if _is_upcoming(item, effective_as_of)])
    filtered = _apply_prediction_detail_options(
        filtered,
        include_k_breakdown=include_k_breakdown,
        include_raw_model_outputs=include_k_breakdown and include_raw_model_outputs,
    )
    return _build_prediction_page(filtered, limit=limit, offset=offset)


def list_prediction_results(
    db: Session,
    league_code: str,
    *,
    game_date_from: dt.date | None,
    game_date_to: dt.date | None,
    team_provider_id: int | None,
    result: str,
    sort: str,
    limit: int,
    offset: int,
    include_k_breakdown: bool = False,
    include_raw_model_outputs: bool = False,
) -> dict[str, Any]:
    normalized_league = _ensure_league(league_code)

    if result not in VALID_RESOLVED_RESULTS:
        raise ValueError(f"Unsupported result filter: {result}")

    rows = _query_prediction_rows(
        db,
        normalized_league,
        prediction_date_from=None,
        prediction_date_to=None,
        game_date_from=game_date_from,
        game_date_to=game_date_to,
        team_provider_id=team_provider_id,
    )
    items = _aggregate_predicted_games(rows, league_code=normalized_league)
    resolved_items = [item for item in items if _is_resolved(item)]

    if result == "correct":
        resolved_items = [item for item in resolved_items if item.get("consensus_correct") is True]
    elif result == "incorrect":
        resolved_items = [item for item in resolved_items if item.get("consensus_correct") is False]

    resolved_items = _sort_predicted_games(resolved_items, sort=sort)
    resolved_items = _apply_prediction_detail_options(
        resolved_items,
        include_k_breakdown=include_k_breakdown,
        include_raw_model_outputs=include_k_breakdown and include_raw_model_outputs,
    )
    return _build_prediction_page(resolved_items, limit=limit, offset=offset)


def _resolve_team_db_id_for_league(
    db: Session,
    *,
    league_id: int,
    team_provider_id: int | None,
) -> int | None:
    if team_provider_id is None:
        return None

    team = db.scalar(
        select(ChlTeam.id).where(
            ChlTeam.league_id == league_id,
            ChlTeam.hockeytech_id == team_provider_id,
        )
    )
    return int(team) if team is not None else None


def _consensus_results_base_stmt(
    *,
    league_id: int,
    team_db_id: int | None,
    result: str,
    game_date_from: dt.date | None,
    game_date_to: dt.date | None,
):
    status_token = func.lower(func.trim(func.coalesce(ChlGame.status, "")))
    period_token = func.lower(func.trim(func.coalesce(ChlGame.period, "")))
    final_status_condition = or_(
        status_token.in_(["4", "5", "6", "final", "final/ot", "final/so", "completed", "game over"]),
        status_token.like("final%"),
        status_token.like("%completed%"),
        period_token.in_(["4", "5", "6", "final", "final/ot", "final/so"]),
        period_token.like("final%"),
    )
    final_game_condition = and_(
        or_(
            ChlGame.provider_final.is_(True),
            and_(ChlGame.provider_final.is_(None), final_status_condition),
        ),
        or_(ChlGame.provider_pending_final.is_(None), ChlGame.provider_pending_final.is_(False)),
    )
    stmt = (
        select(ChlPredictionRecord.game_id, ChlGame.game_date)
        .join(
            ChlGame,
            and_(
                ChlGame.game_id == ChlPredictionRecord.game_id,
                ChlGame.league_id == ChlPredictionRecord.league_id,
            ),
        )
        .where(ChlPredictionRecord.league_id == league_id)
        .where(ChlPredictionRecord.k_value == 15)
        .where(func.coalesce(ChlPredictionRecord.ensemble_correct, ChlPredictionRecord.correct).is_not(None))
        .where(final_game_condition)
        .where(ChlGame.game_date.is_not(None))
    )

    active_version = _active_model_version(_league_code_for_id(league_id))
    if active_version:
        stmt = stmt.where(ChlPredictionRecord.model_version == active_version)

    if game_date_from:
        stmt = stmt.where(ChlGame.game_date >= game_date_from)
    if game_date_to:
        stmt = stmt.where(ChlGame.game_date <= game_date_to)

    if team_db_id is not None:
        stmt = stmt.where(
            or_(
                ChlPredictionRecord.home_team_id == team_db_id,
                ChlPredictionRecord.away_team_id == team_db_id,
            )
        )

    if result == "correct":
        stmt = stmt.where(func.coalesce(ChlPredictionRecord.ensemble_correct, ChlPredictionRecord.correct).is_(True))
    elif result == "incorrect":
        stmt = stmt.where(func.coalesce(ChlPredictionRecord.ensemble_correct, ChlPredictionRecord.correct).is_(False))

    return stmt


def _count_distinct_result_days(db: Session, base_stmt) -> int:
    day_subquery = base_stmt.with_only_columns(ChlGame.game_date).distinct().subquery()
    return int(db.scalar(select(func.count()).select_from(day_subquery)) or 0)


def _fetch_result_day_keys(
    db: Session,
    base_stmt,
    *,
    days_per_page: int,
    offset: int,
) -> list[dt.date]:
    rows = (
        db.execute(
            base_stmt.with_only_columns(ChlGame.game_date)
            .distinct()
            .order_by(ChlGame.game_date.desc())
            .offset(offset)
            .limit(days_per_page)
        )
        .scalars()
        .all()
    )
    return [row for row in rows if isinstance(row, dt.date)]


def _fetch_consensus_game_ids_for_days(
    db: Session,
    base_stmt,
    *,
    day_keys: list[dt.date],
) -> list[int]:
    if not day_keys:
        return []

    rows = (
        db.execute(
            base_stmt.where(ChlGame.game_date.in_(day_keys))
            .with_only_columns(ChlPredictionRecord.game_id)
            .distinct()
        )
        .scalars()
        .all()
    )
    return [int(row) for row in rows]


def _query_prediction_rows_for_game_ids(
    db: Session,
    *,
    league_id: int,
    game_ids: list[int],
) -> list[tuple[ChlPredictionRecord, ChlGame | None, ChlTeam | None, ChlTeam | None, ChlTeam | None, ChlTeam | None]]:
    if not game_ids:
        return []

    home_team = aliased(ChlTeam)
    away_team = aliased(ChlTeam)
    predicted_team = aliased(ChlTeam)
    actual_team = aliased(ChlTeam)

    stmt = (
        select(
            ChlPredictionRecord,
            ChlGame,
            home_team,
            away_team,
            predicted_team,
            actual_team,
        )
        .join(
            ChlGame,
            and_(
                ChlGame.game_id == ChlPredictionRecord.game_id,
                ChlGame.league_id == ChlPredictionRecord.league_id,
            ),
            isouter=True,
        )
        .join(home_team, home_team.id == ChlPredictionRecord.home_team_id)
        .join(away_team, away_team.id == ChlPredictionRecord.away_team_id)
        .join(predicted_team, predicted_team.id == ChlPredictionRecord.predicted_winner_id, isouter=True)
        .join(actual_team, actual_team.id == ChlPredictionRecord.actual_winner_id, isouter=True)
        .where(ChlPredictionRecord.league_id == league_id)
        .where(ChlPredictionRecord.game_id.in_(game_ids))
        .order_by(desc(ChlPredictionRecord.prediction_date), desc(ChlPredictionRecord.id))
    )

    active_version = _active_model_version(_league_code_for_id(league_id))
    if active_version:
        stmt = stmt.where(ChlPredictionRecord.model_version == active_version)

    return db.execute(stmt).all()


def list_prediction_results_by_day(
    db: Session,
    league_code: str,
    *,
    game_date_from: dt.date | None,
    game_date_to: dt.date | None,
    team_provider_id: int | None,
    result: str,
    page: int,
    days_per_page: int,
    include_k_breakdown: bool = False,
    include_raw_model_outputs: bool = False,
) -> dict[str, Any]:
    normalized_league = _ensure_league(league_code)
    league_id = _league_id_for_code(normalized_league)

    if result not in VALID_RESOLVED_RESULTS:
        raise ValueError(f"Unsupported result filter: {result}")

    if page < 1:
        raise ValueError("page must be >= 1")
    if days_per_page < 1:
        raise ValueError("days_per_page must be >= 1")

    team_db_id = _resolve_team_db_id_for_league(
        db,
        league_id=league_id,
        team_provider_id=team_provider_id,
    )
    if team_provider_id is not None and team_db_id is None:
        return {
            "league_code": normalized_league,
            "items": [],
            "page": page,
            "days_per_page": days_per_page,
            "total_days": 0,
            "total_pages": 0,
            "has_more": False,
            "has_prev": False,
        }

    base_stmt = _consensus_results_base_stmt(
        league_id=league_id,
        team_db_id=team_db_id,
        result=result,
        game_date_from=game_date_from,
        game_date_to=game_date_to,
    )

    total_days = _count_distinct_result_days(db, base_stmt)
    if total_days == 0:
        return {
            "league_code": normalized_league,
            "items": [],
            "page": page,
            "days_per_page": days_per_page,
            "total_days": 0,
            "total_pages": 0,
            "has_more": False,
            "has_prev": False,
        }

    total_pages = math.ceil(total_days / days_per_page)
    offset = (page - 1) * days_per_page
    day_keys = _fetch_result_day_keys(
        db,
        base_stmt,
        days_per_page=days_per_page,
        offset=offset,
    )

    if not day_keys:
        return {
            "league_code": normalized_league,
            "items": [],
            "page": page,
            "days_per_page": days_per_page,
            "total_days": total_days,
            "total_pages": total_pages,
            "has_more": False,
            "has_prev": page > 1,
        }

    game_ids = _fetch_consensus_game_ids_for_days(db, base_stmt, day_keys=day_keys)
    rows = _query_prediction_rows_for_game_ids(
        db,
        league_id=league_id,
        game_ids=game_ids,
    )
    games = _aggregate_predicted_games(rows, league_code=normalized_league)
    games = _apply_prediction_detail_options(
        games,
        include_k_breakdown=include_k_breakdown,
        include_raw_model_outputs=include_k_breakdown and include_raw_model_outputs,
    )

    games_by_day: dict[dt.date, list[dict[str, Any]]] = defaultdict(list)
    for game in games:
        game_date = _game_date_value(game)
        if game_date is None:
            continue
        games_by_day[game_date].append(game)

    items: list[dict[str, Any]] = []
    for game_date in day_keys:
        day_games = sorted(
            games_by_day.get(game_date, []),
            key=lambda row: (_scheduled_time_value(row), int(row["game_id"])),
        )
        resolved_games = [game for game in day_games if _is_resolved(game)]
        resolved_games_count = len(resolved_games)
        correct_games_count = sum(1 for game in resolved_games if game.get("consensus_correct") is True)
        resolved_predictions_count = sum(int(game.get("resolved_predictions_count") or 0) for game in day_games)
        correct_predictions_count = sum(int(game.get("correct_predictions_count") or 0) for game in day_games)
        accuracy_pct = (
            round((correct_games_count / resolved_games_count) * 100.0, 2)
            if resolved_games_count > 0
            else None
        )

        items.append(
            {
                "game_date": game_date,
                "games_count": len(day_games),
                "resolved_games_count": resolved_games_count,
                "correct_games_count": correct_games_count,
                "resolved_predictions_count": resolved_predictions_count,
                "correct_predictions_count": correct_predictions_count,
                "live_games_count": sum(1 for game in day_games if game.get("resolution_state") == "live"),
                "awaiting_final_games_count": sum(1 for game in day_games if game.get("resolution_state") == "awaiting_final"),
                "scheduled_games_count": sum(1 for game in day_games if game.get("resolution_state") == "scheduled"),
                # Backward-compatible aliases.
                "resolved_count": resolved_games_count,
                "correct_count": correct_games_count,
                "accuracy_pct": accuracy_pct,
                "games": day_games,
            }
        )

    return {
        "league_code": normalized_league,
        "items": items,
        "page": page,
        "days_per_page": days_per_page,
        "total_days": total_days,
        "total_pages": total_pages,
        "has_more": page < total_pages,
        "has_prev": page > 1,
    }


def list_recent_result_days(
    db: Session,
    league_code: str,
    *,
    days: int,
    team_provider_id: int | None,
    as_of_date: dt.date | None,
    include_k_breakdown: bool = False,
    include_raw_model_outputs: bool = False,
) -> dict[str, Any]:
    normalized_league = _ensure_league(league_code)
    effective_as_of = as_of_date or _league_today(normalized_league)

    rows = _query_prediction_rows(
        db,
        normalized_league,
        prediction_date_from=None,
        prediction_date_to=None,
        game_date_from=None,
        game_date_to=effective_as_of,
        team_provider_id=team_provider_id,
    )
    items = _aggregate_predicted_games(rows, league_code=normalized_league)
    items = _apply_prediction_detail_options(
        items,
        include_k_breakdown=include_k_breakdown,
        include_raw_model_outputs=include_k_breakdown and include_raw_model_outputs,
    )

    grouped: dict[dt.date, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        game_date = _game_date_value(item)
        if game_date is None or game_date > effective_as_of:
            continue
        if not _is_resolved(item):
            continue
        grouped[game_date].append(item)

    day_rows: list[dict[str, Any]] = []
    for game_date in sorted(grouped.keys(), reverse=True)[:days]:
        games = sorted(grouped[game_date], key=lambda row: (_scheduled_time_value(row), int(row["game_id"])))
        resolved_games = [game for game in games if _is_resolved(game)]
        resolved_games_count = len(resolved_games)
        correct_games_count = sum(1 for game in resolved_games if game.get("consensus_correct") is True)
        resolved_predictions_count = sum(int(game.get("resolved_predictions_count") or 0) for game in games)
        correct_predictions_count = sum(int(game.get("correct_predictions_count") or 0) for game in games)
        accuracy_pct = (
            round((correct_games_count / resolved_games_count) * 100.0, 2)
            if resolved_games_count > 0
            else None
        )
        day_rows.append(
            {
                "game_date": game_date,
                "games_count": len(games),
                "resolved_games_count": resolved_games_count,
                "correct_games_count": correct_games_count,
                "resolved_predictions_count": resolved_predictions_count,
                "correct_predictions_count": correct_predictions_count,
                "live_games_count": sum(1 for game in games if game.get("resolution_state") == "live"),
                "awaiting_final_games_count": sum(1 for game in games if game.get("resolution_state") == "awaiting_final"),
                "scheduled_games_count": sum(1 for game in games if game.get("resolution_state") == "scheduled"),
                # Backward-compatible aliases.
                "resolved_count": resolved_games_count,
                "correct_count": correct_games_count,
                "accuracy_pct": accuracy_pct,
                "games": games,
            }
        )

    return {
        "league_code": normalized_league,
        "as_of_date": effective_as_of,
        "days": day_rows,
    }


def _build_daily_summary(prediction_date: dt.date, games: list[dict[str, Any]]) -> dict[str, Any]:
    predictions_count = sum(int(game.get("predictions_count") or 0) for game in games)
    resolved_games_count = sum(int(game.get("resolved_games_count") or 0) for game in games)
    correct_games_count = sum(int(game.get("correct_games_count") or 0) for game in games)
    resolved_predictions_count = sum(int(game.get("resolved_predictions_count") or 0) for game in games)
    correct_predictions_count = sum(int(game.get("correct_predictions_count") or 0) for game in games)
    live_games_count = sum(1 for game in games if game.get("resolution_state") == "live")
    awaiting_final_games_count = sum(1 for game in games if game.get("resolution_state") == "awaiting_final")
    scheduled_games_count = sum(1 for game in games if game.get("resolution_state") == "scheduled")

    accuracy_pct = None
    if resolved_games_count > 0:
        accuracy_pct = round((correct_games_count / resolved_games_count) * 100.0, 2)

    return {
        "prediction_date": prediction_date,
        "games_count": len(games),
        "predictions_count": predictions_count,
        "resolved_games_count": resolved_games_count,
        "correct_games_count": correct_games_count,
        "resolved_predictions_count": resolved_predictions_count,
        "correct_predictions_count": correct_predictions_count,
        "live_games_count": live_games_count,
        "awaiting_final_games_count": awaiting_final_games_count,
        "scheduled_games_count": scheduled_games_count,
        # Backward-compatible aliases.
        "resolved_count": resolved_games_count,
        "correct_count": correct_games_count,
        "accuracy_pct": accuracy_pct,
    }


def list_daily_reports(
    db: Session,
    league_code: str,
    *,
    date_from: dt.date | None,
    date_to: dt.date | None,
    team_provider_id: int | None,
    limit: int,
    offset: int,
) -> list[dict[str, Any]]:
    normalized_league = _ensure_league(league_code)

    rows = _query_prediction_rows(
        db,
        normalized_league,
        prediction_date_from=date_from,
        prediction_date_to=date_to,
        game_date_from=None,
        game_date_to=None,
        team_provider_id=team_provider_id,
    )

    predicted_games = _aggregate_predicted_games(rows, league_code=normalized_league)

    grouped: dict[dt.date, list[dict[str, Any]]] = defaultdict(list)
    for game in predicted_games:
        prediction_date = game["prediction_date"]
        if prediction_date is None:
            continue
        grouped[prediction_date].append(game)

    summaries = [
        _build_daily_summary(prediction_date=prediction_date, games=games)
        for prediction_date, games in grouped.items()
    ]
    summaries.sort(key=lambda item: item["prediction_date"], reverse=True)
    return summaries[offset : offset + limit]


def get_daily_report_detail(
    db: Session,
    league_code: str,
    prediction_date: dt.date,
    *,
    team_provider_id: int | None,
    include_k_breakdown: bool = False,
    include_raw_model_outputs: bool = False,
) -> dict[str, Any]:
    normalized_league = _ensure_league(league_code)

    games = list_predicted_games(
        db,
        normalized_league,
        prediction_date_from=prediction_date,
        prediction_date_to=prediction_date,
        game_date_from=None,
        game_date_to=None,
        team_provider_id=team_provider_id,
        result="all",
        limit=10_000,
        offset=0,
        sort="game_date_desc",
        include_k_breakdown=include_k_breakdown,
        include_raw_model_outputs=include_k_breakdown and include_raw_model_outputs,
    )

    if not games:
        raise DailyReportNotFoundError(f"No prediction report found for {prediction_date.isoformat()}")

    summary = _build_daily_summary(prediction_date=prediction_date, games=games)
    return {
        "league_code": normalized_league,
        "prediction_date": prediction_date,
        "summary": summary,
        "games": games,
    }


def _scorebar_links(snapshot: dict[str, Any] | None) -> dict[str, Any]:
    data = snapshot or {}
    return {
        "ticket_url": data.get("TicketUrl"),
        "game_summary_url": data.get("GameSummaryUrl"),
        "home_audio_url": data.get("HomeAudioUrl"),
        "away_audio_url": data.get("VisitorAudioUrl"),
        "home_video_url": data.get("HomeVideoUrl"),
        "away_video_url": data.get("VisitorVideoUrl"),
        "home_webcast_url": data.get("HomeWebcastUrl"),
        "away_webcast_url": data.get("VisitorWebcastUrl"),
    }


def get_game_detail(db: Session, league_code: str, game_id: int) -> dict[str, Any]:
    normalized_league = _ensure_league(league_code)
    league_id = _league_id_for_code(normalized_league)

    game_row = db.execute(
        _game_with_teams_query().where(ChlGame.league_id == league_id, ChlGame.game_id == game_id)
    ).one_or_none()
    if game_row is None:
        raise GameNotFoundError(f"Game not found: {game_id}")

    game, home_team, away_team = game_row
    game_fields = _serialize_game_fields(game, home_team, away_team, normalized_league)
    game_is_final = game_fields["is_final"]

    predicted_team = aliased(ChlTeam)
    actual_team = aliased(ChlTeam)

    prediction_rows = db.execute(
        select(ChlPredictionRecord, predicted_team, actual_team)
        .join(predicted_team, predicted_team.id == ChlPredictionRecord.predicted_winner_id, isouter=True)
        .join(actual_team, actual_team.id == ChlPredictionRecord.actual_winner_id, isouter=True)
        .where(ChlPredictionRecord.league_id == league_id, ChlPredictionRecord.game_id == game_id)
        .order_by(asc(ChlPredictionRecord.k_value))
    ).all()

    active_version = _active_model_version(normalized_league)
    if active_version:
        prediction_rows = db.execute(
            select(ChlPredictionRecord, predicted_team, actual_team)
            .join(predicted_team, predicted_team.id == ChlPredictionRecord.predicted_winner_id, isouter=True)
            .join(actual_team, actual_team.id == ChlPredictionRecord.actual_winner_id, isouter=True)
            .where(
                ChlPredictionRecord.league_id == league_id,
                ChlPredictionRecord.game_id == game_id,
                ChlPredictionRecord.model_version == active_version,
            )
            .order_by(asc(ChlPredictionRecord.k_value))
        ).all()

    predictions_by_k: list[dict[str, Any]] = []
    for record, predicted, actual in prediction_rows:
        canonical = _canonical_prediction_fields(record, home_team, away_team)
        predictions_by_k.append(
            {
                "k_value": int(record.k_value),
                "home_team_probability": _to_float(record.home_team_probability),
                "away_team_probability": _to_float(record.away_team_probability),
                "predicted_winner_db_team_id": int(predicted.id) if predicted else None,
                "predicted_winner_provider_team_id": int(predicted.hockeytech_id) if predicted else None,
                "predicted_winner_name": predicted.name if predicted else None,
                "actual_winner_db_team_id": int(actual.id) if actual and game_is_final else None,
                "actual_winner_provider_team_id": int(actual.hockeytech_id) if actual and game_is_final else None,
                "actual_winner_name": actual.name if actual and game_is_final else None,
                "correct": record.correct if game_is_final else None,
                "ensemble_home_team_probability": canonical["home_team_probability"],
                "ensemble_away_team_probability": canonical["away_team_probability"],
                "ensemble_predicted_winner_db_team_id": canonical["predicted_winner_db_team_id"],
                "ensemble_predicted_winner_provider_team_id": canonical["predicted_winner_provider_team_id"],
                "ensemble_predicted_winner_name": canonical["predicted_winner_name"],
                "ensemble_actual_winner_db_team_id": canonical["actual_winner_db_team_id"] if game_is_final else None,
                "ensemble_actual_winner_provider_team_id": canonical["actual_winner_provider_team_id"] if game_is_final else None,
                "ensemble_actual_winner_name": canonical["actual_winner_name"] if game_is_final else None,
                "ensemble_correct": canonical["correct"] if game_is_final else None,
                "model_version": record.model_version,
                "model_family": record.model_family,
                "raw_model_outputs": record.raw_model_outputs,
            }
        )

    consensus = _choose_consensus_prediction(predictions_by_k)
    resolved_predictions_count = sum(1 for row in predictions_by_k if game_is_final and row.get("correct") is not None)
    correct_predictions_count = sum(1 for row in predictions_by_k if row.get("correct") is True)
    resolved_games_count = 1 if game_is_final and consensus and consensus.get("ensemble_correct") is not None else 0
    correct_games_count = 1 if game_is_final and consensus and consensus.get("ensemble_correct") is True else 0

    return {
        **game_fields,
        "scoring_breakdown": game.scoring_breakdown,
        "shots_on_goal": game.shots_on_goal,
        "power_play": game.power_play,
        "fow": game.fow,
        "links": _scorebar_links(game.scorebar_snapshot),
        "predictions_by_k": predictions_by_k,
        "consensus_k_value": consensus["k_value"] if consensus else None,
        "consensus_predicted_winner_db_team_id": consensus["ensemble_predicted_winner_db_team_id"] if consensus else None,
        "consensus_predicted_winner_provider_team_id": consensus["ensemble_predicted_winner_provider_team_id"] if consensus else None,
        "consensus_predicted_winner_name": consensus["ensemble_predicted_winner_name"] if consensus else None,
        "consensus_home_probability": consensus["ensemble_home_team_probability"] if consensus else None,
        "consensus_away_probability": consensus["ensemble_away_team_probability"] if consensus else None,
        "consensus_correct": consensus["ensemble_correct"] if consensus else None,
        "resolved_games_count": resolved_games_count,
        "correct_games_count": correct_games_count,
        "resolved_predictions_count": resolved_predictions_count,
        "correct_predictions_count": correct_predictions_count,
        "resolved_count": resolved_games_count,
        "correct_count": correct_games_count,
    }
