"""Audit or repair prediction settlement using provider-final game state."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import Counter

from sqlalchemy import select

from db.models import ChlGame, ChlPredictionRecord
from db.session import SessionLocal
from services.data_backend import CHL_LEAGUES, require_supported_league_code
from services.game_resolution import is_game_final, resolution_state
from services.prediction_pipeline import _update_prediction_record_correctness


def _game_dates(db, league_id: int, date_from: dt.date | None, date_to: dt.date | None) -> list[dt.date]:
    stmt = select(ChlGame.game_date).join(
        ChlPredictionRecord,
        (ChlPredictionRecord.league_id == ChlGame.league_id)
        & (ChlPredictionRecord.game_id == ChlGame.game_id),
    ).where(ChlGame.league_id == league_id, ChlGame.game_date.is_not(None)).distinct()
    if date_from is not None:
        stmt = stmt.where(ChlGame.game_date >= date_from)
    if date_to is not None:
        stmt = stmt.where(ChlGame.game_date <= date_to)
    return [value for value in db.scalars(stmt.order_by(ChlGame.game_date.asc())).all() if isinstance(value, dt.date)]


def _audit(db, league_id: int, dates: list[dt.date]) -> dict[str, int]:
    games = db.scalars(
        select(ChlGame).where(ChlGame.league_id == league_id, ChlGame.game_date.in_(dates))
    ).all() if dates else []
    states = Counter(
        resolution_state(
            status=game.status,
            period=game.period,
            provider_final=getattr(game, "provider_final", None),
            provider_pending_final=getattr(game, "provider_pending_final", None),
            home_score=game.home_goal_count,
            away_score=game.away_goal_count,
        )
        for game in games
    )
    game_ids = [int(game.game_id) for game in games]
    records = db.scalars(
        select(ChlPredictionRecord).where(
            ChlPredictionRecord.league_id == league_id,
            ChlPredictionRecord.game_id.in_(game_ids),
        )
    ).all() if game_ids else []
    final_ids = {int(game.game_id) for game in games if is_game_final(
        status=game.status,
        period=game.period,
        provider_final=getattr(game, "provider_final", None),
        provider_pending_final=getattr(game, "provider_pending_final", None),
        home_score=game.home_goal_count,
        away_score=game.away_goal_count,
    )}
    stale_outcomes = sum(
        1 for record in records
        if int(record.game_id) not in final_ids
        and any(value is not None for value in (
            record.actual_winner_id,
            record.correct,
            record.ensemble_actual_winner_id,
            record.ensemble_correct,
        ))
    )
    return {
        "games": len(games),
        "prediction_rows": len(records),
        "final_games": states.get("final", 0),
        "live_games": states.get("live", 0),
        "awaiting_final_games": states.get("awaiting_final", 0),
        "scheduled_games": states.get("scheduled", 0),
        "unknown_games": states.get("unknown", 0),
        "stale_outcome_rows": stale_outcomes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit", "repair"), default="audit")
    parser.add_argument("--league", default=None)
    parser.add_argument("--date-from", type=dt.date.fromisoformat)
    parser.add_argument("--date-to", type=dt.date.fromisoformat)
    args = parser.parse_args()

    leagues = [require_supported_league_code(args.league)] if args.league else list(CHL_LEAGUES)
    output: dict[str, object] = {"mode": args.mode, "leagues": {}}
    with SessionLocal() as db:
        for league_code in leagues:
            league_id = int(CHL_LEAGUES[league_code]["id"])
            dates = _game_dates(db, league_id, args.date_from, args.date_to)
            before = _audit(db, league_id, dates)
            after = before
            if args.mode == "repair":
                for game_date in dates:
                    _update_prediction_record_correctness(db, game_date, league_code=league_code)
                after = _audit(db, league_id, dates)
            output["leagues"][league_code] = {"dates": len(dates), "before": before, "after": after}
    print(json.dumps(output, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
