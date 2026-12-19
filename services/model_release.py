"""Public probabilities only. Validate the selected file again on every replacement."""
import datetime as dt
import gzip
import json
import logging
import re
import zlib
from functools import lru_cache
from pathlib import Path

ROOT = Path("reports/model-releases")
VERSION_PATTERN = re.compile(r"[a-z0-9][a-z0-9.-]{0,63}")


def validate(data, league, version):
    if (not isinstance(data, dict) or data["schema"] != 1 or data["league"] != league
            or not VERSION_PATTERN.fullmatch(version) or data["version"] != version
            or not all(isinstance(data[k], str) and 0 < len(data[k]) <= 64 for k in ("method", "label"))
            or not data["replays"]):
        raise ValueError("Invalid model release")
    generated = dt.datetime.fromisoformat(data["generated"])
    if generated.tzinfo is None or generated > dt.datetime.now(dt.UTC) + dt.timedelta(seconds=30):
        raise ValueError("Invalid release time")
    for field in ("picks", "replays"):
        if not isinstance(data[field], dict):
            raise ValueError("Invalid game index")
        for key, row in data[field].items():
            p = row["home_probability"]
            if not key.isdecimal() or type(p) not in (int, float) or not 0 < p < 1:
                raise ValueError("Invalid probability")
            if field == "picks":
                start = dt.datetime.fromisoformat(row["scheduled_time_utc"])
                issued = dt.datetime.fromisoformat(row["issued"])
                if (not issued <= generated or not start - dt.timedelta(hours=36) <= issued < start
                        or dt.date.fromisoformat(row["features_through"]) >= dt.date.fromisoformat(row["game_date"])
                        or row["home_team_id"] == row["away_team_id"]):
                    raise ValueError("Invalid pregame forecast")
            elif (dt.date.fromisoformat(row["trained"]) >= dt.date.fromisoformat(row["date"])
                  or row["home"] == row["away"] or row["home_goals"] == row["away_goals"]
                  or row["phase"] not in ("development", "evaluation", "frozen")):
                raise ValueError("Invalid replay")
    return data


def read(path, league, version):
    with gzip.open(path, "rt") as stream:
        return validate(json.load(stream), league, version)


@lru_cache(maxsize=4)
def _load(path, league, version, inode, mtime):
    try:
        return read(path, league, version)
    except (ValueError, TypeError, KeyError, OSError, EOFError, OverflowError, zlib.error):
        logging.getLogger(__name__).exception("Invalid model release for %s", league)
        return None


def active(league):
    if league not in ("whl", "nhl"):
        return None
    try:
        directory = ROOT / league
        target = (directory / "active").readlink()
        if target.name != str(target) or not target.name.endswith(".json.gz"):
            return None
        path = directory / target
        stat = path.stat()
        return _load(path, league, target.name.removesuffix(".json.gz"), stat.st_ino, stat.st_mtime_ns)
    except OSError:
        return None


def metadata(release):
    return {k: release[k] for k in ("version", "label", "method")} if release else None


def pick_for(game, release, state):
    if not release or state not in ("scheduled", "live", "awaiting_final", "final"):
        return None
    row = release["picks"].get(str(game.game_id))
    start = game.scheduled_time_utc
    if not row or not start:
        return None
    if start.tzinfo is None:
        start = start.replace(tzinfo=dt.UTC)
    if ((row["game_date"], row["home_team_id"], row["away_team_id"])
            != (str(game.game_date), game.home_team_id, game.away_team_id)
            or dt.datetime.fromisoformat(row["scheduled_time_utc"]) != start
            or dt.datetime.fromisoformat(row["issued"]) > dt.datetime.now(dt.UTC)):
        return None
    home = row["home_probability"] >= .5
    correct = None
    if state == "final" and game.home_goal_count != game.away_goal_count:
        correct = home == (game.home_goal_count > game.away_goal_count)
    return {**metadata(release), "issued": row["issued"], "features_through": row["features_through"],
            "home_probability": row["home_probability"], "winner_side": "home" if home else "away",
            "correct": correct}
