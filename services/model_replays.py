"""Read only verified historical probabilities. No access to live model state."""

import datetime as dt
import gzip
import json
import logging
import zlib
from functools import lru_cache
from pathlib import Path

from services import model_release

EXPORT = Path("reports/model-replays/v4.json.gz")
VERSION = "v4-20261214"
METHODS = {"whl": "combined", "nhl": "blend"}


@lru_cache(maxsize=1)
def _load(path, inode, modified):
    try:
        with gzip.open(path, "rt") as stream:
            payload = json.load(stream)
        if payload["version"] != VERSION:
            raise ValueError("Unexpected replay version")
        for league in METHODS:
            if not isinstance(payload[league], dict):
                raise ValueError("Invalid replay index")
        return payload
    except (ValueError, KeyError, TypeError, OSError, EOFError, zlib.error):
        logging.getLogger(__name__).exception("Replay export unavailable. Serving scores without replays.")
        return {}


def replay_index(league):
    if league not in METHODS:
        return {}
    try:
        stat = EXPORT.stat()
    except OSError:
        return {}
    return _load(EXPORT, stat.st_ino, stat.st_mtime_ns).get(league, {})


def matched_replay(game, league, index, release=None):
    """Call only for confirmed finals. Corrections invalidate the old matchup."""
    row = index.get(str(game.game_id))
    if not isinstance(row, dict):
        return None
    try:
        if (
            (row["date"], row["home"], row["away"], row["home_goals"], row["away_goals"])
            != (str(game.game_date), game.home_team_id, game.away_team_id, game.home_goal_count, game.away_goal_count)
            or game.home_goal_count == game.away_goal_count
            or dt.date.fromisoformat(row["trained"]) >= game.game_date
            or row["phase"] not in ("development", "evaluation", "frozen")
        ):
            return None
        probability = row["home_probability"]
        if type(probability) not in (float, int) or not 0 <= probability <= 1:
            return None
        return {
            **(model_release.metadata(release) or {"version": VERSION, "label": "V4", "method": METHODS[league]}),
            "phase": row["phase"],
            "trained_through": row["trained"], "home_probability": probability,
            "winner_side": "home" if probability >= 0.5 else "away",
            "correct": (probability >= 0.5) == (game.home_goal_count > game.away_goal_count),
        }
    except (KeyError, TypeError, ValueError):
        return None
