"""Experimental, pre-start V4 estimates. Never substitute for a published record."""

import datetime as dt
import json
from functools import lru_cache
from pathlib import Path

from services.model_replays import VERSION, METHODS

EXPORT = Path("reports/model-previews/v4.json")


@lru_cache(maxsize=1)
def _read(path, inode, modified):
    try:
        payload = json.loads(path.read_bytes())
        if isinstance(payload, dict) and payload.get("version") == VERSION:
            return payload
    except (ValueError, OSError):
        pass
    return {}


def preview_for(game, league, state):
    if league not in METHODS or state != "scheduled" or not game.scheduled_time_utc:
        return None
    start = game.scheduled_time_utc
    if start.tzinfo is None:
        start = start.replace(tzinfo=dt.UTC)
    now = dt.datetime.now(dt.UTC)
    if start <= now or game.home_goal_count is not None or game.away_goal_count is not None:
        return None
    try:
        stat = EXPORT.stat()
        row = _read(EXPORT, stat.st_ino, stat.st_mtime_ns)[league][str(game.game_id)]
        probability = row["home_probability"]
        issued = dt.datetime.fromisoformat(row["issued"])
        through = dt.date.fromisoformat(row["features_through"])
        if (
            (row["game_date"], row["home_team_id"], row["away_team_id"])
            != (str(game.game_date), game.home_team_id, game.away_team_id)
            or dt.datetime.fromisoformat(row["scheduled_time_utc"]) != start
            or not dt.date(2026, 12, 14) <= through < game.game_date
            or not start - dt.timedelta(hours=36) <= issued <= now < start
            or type(probability) not in (int, float) or not 0 < probability < 1
        ):
            return None
        return {
            "version": VERSION, "method": METHODS[league], "issued": issued,
            "features_through": through, "home_probability": probability,
            "winner_side": "home" if probability >= 0.5 else "away",
        }
    except (OSError, KeyError, TypeError, ValueError, IndexError):
        return None
