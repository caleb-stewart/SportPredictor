"""Reconcile missing WHL scores with an independent archive and fresh HockeyTech finals.

Run from the project root as python -m scripts.restore_whl_finals DIRECTORY.
The directory contains whl-finals.jsonl (normalized clock results), whl-archive.jsonl
(previously verified results), and whl-schedule.jsonl (schedule metadata for inserts).
Only a matching --apply-digest commits the entire reviewed batch. No picks are generated.
"""

import argparse
import datetime as dt
import hashlib
import json
from collections import Counter
from pathlib import Path

from sqlalchemy import select

from db.models import ChlGame, ChlPredictionRecord, ChlTeam
from services.game_resolution import is_game_final
from services.leagues import _league_id_for_code

IDENTITY = ("game_id", "season_id", "game_date", "home_team_id", "away_team_id")
SCORES = ("home_goal_count", "away_goal_count")
STATS = (
    "home_shots_on_goal_total", "away_shots_on_goal_total",
    "home_faceoff_win_percentage", "away_faceoff_win_percentage",
    "home_power_play_percentage", "away_power_play_percentage",
    "scoring_breakdown", "shots_on_goal", "power_play", "fow",
)
SOURCES = ("whl-finals", "whl-archive", "whl-schedule")


def load_batch(directory):
    digest = hashlib.sha256()
    sources = []
    for name in SOURCES:
        data = (directory / f"{name}.jsonl").read_bytes()
        digest.update(hashlib.sha256(data).digest())
        records = {}
        for line in data.splitlines():
            row = json.loads(line)
            game_id = int(row["game_id"])
            if game_id in records:
                raise ValueError(f"Duplicate {name} game {game_id}")
            records[game_id] = row
        sources.append(records)
    return digest.hexdigest(), sources


def verify(row, other, fields):
    if any(str(row[key]) != str(other[key]) for key in fields):
        raise ValueError(f"Conflicting game data for {row['game_id']}")


def settle_missing(db, game, teams):
    """Only fill empty outcome fields for authentic pregame records."""
    picks = db.scalars(select(ChlPredictionRecord).where(
        ChlPredictionRecord.league_id == game.league_id,
        ChlPredictionRecord.game_id == game.game_id,
        ChlPredictionRecord.prediction_date < game.scheduled_time_utc,
    ).with_for_update()).all() if game.scheduled_time_utc else []
    home, away = teams[game.home_team_id], teams[game.away_team_id]
    winner = home if game.home_goal_count > game.away_goal_count else away
    settled = 0
    for pick in picks:
        if pick.created_at and pick.created_at >= game.scheduled_time_utc:
            continue
        if (pick.home_team_id, pick.away_team_id) != (home, away):
            raise ValueError(f"Pick teams differ for {game.game_id}")
        for prefix in ("", "ensemble_"):
            predicted = getattr(pick, prefix + "predicted_winner_id")
            if predicted is None:
                continue
            if predicted not in (home, away):
                raise ValueError(f"Unknown predicted winner for {game.game_id}")
            for field, value in (("actual_winner_id", winner), ("correct", predicted == winner)):
                current = getattr(pick, prefix + field)
                if current is not None and current != value:
                    raise ValueError(f"Conflicting grade for {game.game_id}")
                if current is None:
                    setattr(pick, prefix + field, value)
        settled += 1
    return settled


def restore(db, finals, archive, schedule):
    league = _league_id_for_code("whl")
    now = dt.datetime.now(dt.UTC)
    teams = dict(db.execute(select(ChlTeam.hockeytech_id, ChlTeam.id).where(ChlTeam.league_id == league)).all())
    counts = Counter()
    if not finals or finals.keys() != archive.keys():
        raise ValueError("Clock and archive game IDs must match")
    for gid, row in sorted(finals.items()):
        verify(row, archive[gid], IDENTITY + SCORES)
        date = dt.date.fromisoformat(row["game_date"])
        if (row["provider_final"] is not True or row.get("provider_pending_final")
                or date >= now.date() or row["home_team_id"] == row["away_team_id"]
                or row["home_team_id"] not in teams or row["away_team_id"] not in teams
                or row["home_goal_count"] == row["away_goal_count"]
                or any(type(row[k]) is not int or row[k] < 0 for k in SCORES)
                or not row["home_shots_on_goal_total"] or not row["away_shots_on_goal_total"]):
            raise ValueError(f"Invalid WHL final {gid}")
        game = db.scalar(select(ChlGame).where(
            ChlGame.league_id == league, ChlGame.game_id == gid
        ).with_for_update())
        if game is None:
            meta = schedule[gid]
            verify(row, meta, IDENTITY + SCORES)
            start = dt.datetime.fromisoformat(meta["scheduled_time_utc"])
            if meta["provider_final"] is not True or start.tzinfo is None or start >= now or start.date() != date:
                raise ValueError(f"Invalid schedule metadata for {gid}")
            season = db.scalar(select(ChlGame.season_name).where(
                ChlGame.league_id == league, ChlGame.season_id == row["season_id"],
                ChlGame.season_name.is_not(None),
            ).distinct().limit(1))
            if not season:
                raise ValueError(f"Unknown season for {gid}")
            game = ChlGame(
                league_id=league, game_id=gid, game_date=date, scheduled_time_utc=start,
                season_id=row["season_id"], season_name=season, created_at=now,
                **{k: meta[k] for k in ("home_team_id", "away_team_id", "home_team", "away_team", "venue", "game_number")},
            )
            db.add(game)
            counts["inserted"] += 1
        else:
            verify(row, vars(game), IDENTITY)
            if is_game_final(status=game.status, period=game.period, provider_final=game.provider_final,
                             provider_pending_final=game.provider_pending_final):
                verify(row, vars(game), SCORES)
                counts["already_final"] += 1
                continue
            counts["completed"] += 1
        for key in SCORES + STATS + ("period", "status"):
            setattr(game, key, row[key])
        game.provider_final = True
        game.provider_pending_final = False
        game.updated_at = now
        counts["pregame_rows"] += settle_missing(db, game, teams)
    db.flush()
    return counts


def main():
    from db.session import SessionLocal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--apply-digest")
    args = parser.parse_args()
    digest, sources = load_batch(args.directory)
    if args.apply_digest and digest != args.apply_digest:
        raise ValueError("Batch changed since review")
    with SessionLocal() as db:
        counts = restore(db, *sources)
        if args.apply_digest:
            db.commit()
        else:
            db.rollback()
        print("committed" if args.apply_digest else "rolled back", digest, dict(counts))


if __name__ == "__main__":
    main()
