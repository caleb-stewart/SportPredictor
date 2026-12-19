"""Insert only missing 2015–22 NHL regular-season finals from the frozen NHL Stats archive.

Pass the baseline directory and a release file. Review a dry run before using
--apply-digest. No prediction records, model properties or existing games are updated.
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
from decimal import Decimal
from pathlib import Path

from sqlalchemy import insert, select

from db.models import ChlGame, ChlIngestRun, ChlLeague, ChlTeam
from db.session import SessionLocal
from services.model_release import read
from services.nhl_ingest import nhl_writer_lock

MANIFEST = "1deb41e4e5037f20249101fa5269e051ae3e19efa3532b96314447f220830305"
YEARS = range(2015, 2023)
IDENTITY = ("season_id", "game_date", "home_team_id", "away_team_id", "home_goal_count", "away_goal_count")


def archive(directory, replays):
    raw = (directory / "checksums.sha256").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Unexpected archive manifest")
    hashes = {name: sha for sha, name in (line.split() for line in raw.decode().splitlines())}
    games = {}
    for year in YEARS:
        file = f"nhl-{year}.csv"
        data = (directory / file).read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[file]:
            raise ValueError(f"Changed archive file {file}")
        for row in csv.DictReader(io.StringIO(data.decode())):
            key = int(row["game_id"])
            if (key in games or int(row["league_id"]) != 4 or key // 10000 != year * 100 + 2
                    or row["season_id"] != f"{year}{year+1}"):
                raise ValueError(f"Conflicting game or season {key}")
            entry = replays[str(key)]
            game = dict(league_id=4, game_id=key, season_id=row["season_id"],
                        season_name=f"{year}-{str(year+1)[2:]} Regular Season",
                        game_date=dt.date.fromisoformat(row["game_date"]), status="Final",
                        provider_final=True, provider_pending_final=False,
                        scorebar_snapshot={"_team_stats": {"source": "nhl_stats_archive",
                                            "complete": False, "sha256": hashes[file]}})
            if entry["date"] != row["game_date"]:
                raise ValueError(f"Date mismatch {key}")
            for side in ("home", "away"):
                for metric in ("team_id", "goal_count", "shots_on_goal_total"):
                    name = f"{side}_{metric}"
                    game[name] = int(row[name])
                for metric in ("power_play_percentage", "faceoff_win_percentage"):
                    name = f"{side}_{metric}"
                    game[name] = Decimal(row[name]) if row[name] else None
                if (entry[side] != game[f"{side}_team_id"] or entry[side + "_goals"] != game[f"{side}_goal_count"]
                        or game[f"{side}_shots_on_goal_total"] <= 0):
                    raise ValueError(f"Score or identity mismatch {key}")
            games[key] = game
    return games


def missing(games, stored, teams):
    todo = []
    for key, game in sorted(games.items()):
        existing = stored.get(key)
        if existing is not None:
            if (not existing.provider_final or existing.provider_pending_final
                    or any(getattr(existing, k) != game[k] for k in IDENTITY)):
                raise ValueError(f"Stored game differs from archived final {key}")
            continue
        todo.append(dict(game, home_team=teams[game["home_team_id"]], away_team=teams[game["away_team_id"]]))
    return todo


def run(directory, release, apply_digest):
    data = read(release, "nhl", release.name.removesuffix(".json.gz"))
    games = archive(directory, data["replays"])
    with SessionLocal() as db, nhl_writer_lock(db) as acquired:
        if not acquired or db.scalar(select(ChlLeague.code).where(ChlLeague.id == 4)) != "nhl":
            raise RuntimeError("NHL writer busy or unexpected league")
        teams = dict(db.execute(select(ChlTeam.hockeytech_id, ChlTeam.name).where(ChlTeam.league_id == 4)).all())
        stored = {g.game_id: g for g in db.scalars(select(ChlGame).where(
            ChlGame.league_id == 4, ChlGame.game_id.in_(games.keys())
        ))}
        rows = missing(games, stored, teams)
        digest = hashlib.sha256((MANIFEST + ",".join(str(row["game_id"]) for row in rows)).encode()).hexdigest()
        print(len(games), "verified,", len(stored), "existing,", len(rows), "missing,", digest)
        if not apply_digest or not rows:
            return
        if digest != apply_digest:
            raise ValueError("Batch changed since dry run")
        now = dt.datetime.now(dt.UTC)
        db.execute(insert(ChlGame.__table__), [dict(g, created_at=now, updated_at=now) for g in rows])
        db.add(ChlIngestRun(league_id=4, status="completed", mode="nhl_verified_archive",
                            started_at=now, completed_at=dt.datetime.now(dt.UTC),
                            selected_season_ids=sorted({g["season_id"] for g in rows}),
                            counts_json={"inserted": len(rows), "existing": len(stored), "batch": digest}))
        db.commit()
        print("Committed", len(rows), "new finals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("release", type=Path)
    parser.add_argument("--apply-digest")
    args = parser.parse_args()
    run(args.directory, args.release, args.apply_digest)
