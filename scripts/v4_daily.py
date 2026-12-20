"""Incremental private forecasts and paired evaluation for one frozen V4 experiment."""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from scripts import development_trial, elo_trial, goal_trial, player_trial, pregame_trial, strength_trial
from scripts.archive_hockey_v4 import GOALIES, MONEYPUCK, Archive, atomic, team_file
from scripts.compare_hockey_history import clean_games
from scripts.season_trial import run_trial
from scripts.shadow_hockey_v4 import evaluate, first_write, record, upcoming
from scripts.v4_availability import compare, current_report, issue, refresh_nhl, store_players
from scripts.v4_feed import retry_time
from scripts.v4_review import checkpoint, model_digest
from services.hockey_v4 import shot_quality, validated_goalies


def encoded(data):
    return json.dumps(data, sort_keys=True, allow_nan=False).encode()


def preserve(directory, data):
    directory.mkdir(parents=True, exist_ok=True)
    raw = encoded(data)
    digest = hashlib.sha256(raw).hexdigest()
    path = directory / f"{digest}.json.gz"
    if not path.exists():
        atomic(path, gzip.compress(raw, mtime=0))
    elif gzip.decompress(path.read_bytes()) != raw:
        raise ValueError("Archive checksum mismatch")
    return digest


def prior_results(rows, league, through, day):
    valid = []
    missing = []
    for row in rows:
        if (
            row["league_id"] != {"whl": 1, "nhl": 4}[league]
            or not through.isoformat() < row["game_date"] < day.isoformat()
        ):
            continue
        if (
            not row["provider_final"]
            or row["provider_pending_final"]
            or (league == "nhl" and not row["verified_stats"])
            or row["home_goal_count"] == row["away_goal_count"]
            or any(
                row.get(f"{s}_goal_count") is None or not row.get(f"{s}_shots_on_goal_total")
                for s in ("home", "away")
            )
        ):
            missing.append(row["game_id"])
            continue
        valid.append(row)
    if not valid:
        return pd.DataFrame(), missing
    games = clean_games(pd.DataFrame(valid))
    if len(games) != len(valid):
        raise ValueError("Conflicting same-day results")
    return games, missing


def daily_goalies(client, root, games):
    archive = Archive(root / "nhl", 1)
    records = defaultdict(list)
    for date in games.game_date.dt.date.unique():
        params = {
            "cayenneExp": f'gameTypeId=2 and gameDate="{date}"',
            "limit": 100,
            "isGame": "true",
            "isAggregate": "false",
        }

        def validate(data, day=date):
            result = json.loads(data)
            if (
                not result["data"]
                or result["total"] != len(result["data"])
                or any(r["gameDate"] != day.isoformat() for r in result["data"])
            ):
                raise ValueError("Incomplete NHL day")
            return result["data"]

        for row in archive.fetch(client, GOALIES, params, validate):
            records[row["gameId"]].append(row)
    return validated_goalies(records, games)


def team_context(data, games):
    """Retain the matched rows of the existing download for independent replays."""
    stream = io.BytesIO(data)
    header = stream.readline()
    index = header.strip().split(b",").index(b"gameId")
    allowed = {str(int(gid)).encode() for gid in games.game_id}
    lines = (line for line in stream if line.split(b",", index + 1)[index] in allowed)
    return gzip.compress(header + b"".join(lines), mtime=0)


def daily_quality(client, root, day, games):
    # Keep the exact model inputs and the source digest. Avoid a second
    # historical archive for each day's 129 MB rolling league file.
    path = root / f"quality-{day}.json"
    if not path.exists():
        response = client.get(MONEYPUCK, timeout=90).raise_for_status()
        data = team_file(response.content)
        q = shot_quality(io.BytesIO(data), games)
        context = root / f"situations-{day}.csv.gz"
        if not context.exists():
            try:
                atomic(context, team_context(data, games))
            except (OSError, ValueError, IndexError) as error:
                print("Optional NHL context archive unavailable", type(error).__name__, file=sys.stderr)
        first_write(
            path,
            {
                "source": MONEYPUCK,
                "credit": "MoneyPuck.com",
                "sha256": hashlib.sha256(data).hexdigest(),
                "retrieved": dt.datetime.now(dt.UTC).isoformat(),
                "quality": {str(k): v.tolist() for k, v in q.items()},
            },
        )
    return {int(k): np.array(v) for k, v in json.loads(path.read_text())["quality"].items()}


def update_optional(root, day, games, cooldowns, warnings):
    values = []
    with httpx.Client(timeout=30) as client:
        for provider, fetch in [
            ("nhl", lambda: daily_goalies(client, root, games)),
            ("moneypuck", lambda: daily_quality(client, root, day, games)),
        ]:
            if cooldowns.get(provider, 0) > time.time():
                warnings.append([provider, "cooldown"])
                values.append({})
                continue
            try:
                values.append(fetch())
            except (httpx.HTTPError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                delay = time.time() + 3600
                if isinstance(exc, httpx.HTTPStatusError):
                    delay = max(delay, retry_time(exc.response))
                    if exc.response.status_code in (401, 403):
                        delay = max(delay, time.time() + 86400)
                cooldowns[provider] = delay
                warnings.append([provider, type(exc).__name__])
                values.append({})
    return values


def run(root, through, payload, now):
    # Noon UTC starts the new forecast slate. A 02:00 UTC game belongs
    # to the preceding local date. Never use a result from the target day.
    day = (now - dt.timedelta(hours=12)).date()
    exp = through.strftime("%Y%m%d")
    daily = root / "daily" / exp
    dest = root / "shadow" / exp
    daily.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    rows = payload["games"]
    if not rows or abs((now - dt.datetime.fromisoformat(payload["asof"])).total_seconds()) > 600:
        raise ValueError("Stale or empty export")
    schedule = preserve(daily / "schedules", rows)
    cooldowns = payload["cooldowns"]
    warnings = payload["lineup_errors"]
    atomic(daily / "cooldowns.json", encoded(cooldowns))
    store_players(daily, payload.get("players", []))
    for item in payload["observations"]:
        observed = dt.datetime.fromisoformat(item["observed"])
        if observed >= dt.datetime.fromisoformat(item["scheduled"]) or observed > now:
            raise ValueError("Invalid lineup capture time")
        directory = daily / "lineups" / f"{item['league']}-{item['game_id']}"
        directory.mkdir(parents=True, exist_ok=True)
        first_write(directory / (observed.strftime("%Y%m%dT%H%M%S%fZ") + ".json"), item)
    if not payload.get("late") and any(o["league"] == "nhl" for o in payload["observations"]):
        refresh_nhl(daily, day, now, cooldowns, warnings)
        atomic(daily / "cooldowns.json", encoded(cooldowns))
    for item in payload["observations"]:
        try:
            issue(daily, dest, item)
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            warnings.append([item["league"], item["game_id"], type(exc).__name__])
    if payload.get("late"):
        # Never replace the full daily summary or launch ordinary data refreshes.
        for league in {o["league"] for o in payload["observations"]}:
            history, _ = prior_results(rows, league, through, day)
            model_dir = root / "models" / exp / league
            try:
                player_trial.issue(
                    daily, model_dir, league, payload["observations"], history, rows, model_digest(model_dir)
                )
            except (KeyError, ValueError, TypeError, OSError, AttributeError, RuntimeError) as exc:
                warnings.append([league, "player_trial", type(exc).__name__])
        report = {
            "asof": payload["asof"],
            "requested": payload["late"],
            "warnings": warnings,
            "schedule": schedule,
            "code": os.getenv("V4_COMMIT"),
            "observed": [o["game_id"] for o in payload["observations"]],
            "issued": [k for k in payload["late"] if (daily / "comparisons" / f"{k}.json").exists()],
        }
        preserve(daily / "late-reports", report)
        return report
    report = {
        "day": str(day),
        "schedule": schedule,
        "warnings": warnings,
        "code": os.getenv("V4_COMMIT"),
        "credit": "NHL, HockeyTech and MoneyPuck.com",
        "leagues": {},
    }
    for league in ["whl", "nhl"]:
        after = day - dt.timedelta(days=1)
        history, missing = prior_results(rows, league, through, day)
        info = {"unresolved_prior": missing, "new_history": len(history)}
        model_dir = root / "models" / exp / league
        fresh = [
            r
            for r in rows
            if r["game_date"] == day.isoformat() and not (dest / f"{league}-{r['game_id']}.json").exists()
        ]
        eligible = upcoming(fresh, league, now, after)
        if (
            not eligible.empty
            and day > through
            and day.year - int(day.month < 7) == through.year - int(through.month < 7)
        ):
            quality, goalies = {}, {}
            if league == "nhl" and len(history):
                goalies, quality = update_optional(daily, day, history, cooldowns, warnings)
                atomic(daily / "cooldowns.json", encoded(cooldowns))
            # Never issue stale ratings for a team with an unresolved recent game.
            blocked = {
                r[k]
                for r in rows
                if r["game_id"] in missing and (day - dt.date.fromisoformat(r["game_date"])).days <= 2
                for k in ("home_team_id", "away_team_id")
            }
            fresh = [
                r for r in fresh if r["home_team_id"] not in blocked and r["away_team_id"] not in blocked
            ]
            record(
                model_dir,
                fresh,
                dest,
                history=history,
                feature_date=after,
                quality=quality,
                goalies=goalies,
                snapshot=schedule,
            )
        info.update(evaluate(rows, dest, league))
        attempts = list((daily / "late-attempts").glob(f"{league}-*.json"))
        info["late_lineups"] = {
            "requested": len(attempts),
            "recovered": sum((daily / "comparisons" / p.name).exists() for p in attempts),
        }
        info["lineup_games"] = len(list((daily / "lineups").glob(f"{league}-*")))
        model_sha = model_digest(model_dir)
        matched = {}
        info["lineup_trial"] = compare(daily, rows, league, eligible=matched, dest=dest, model_sha=model_sha)
        info["lineup_review"] = checkpoint(
            daily,
            league,
            matched,
            asof=payload["asof"],
            schedule=schedule,
            code=report["code"],
            model_sha=model_sha,
        )
        injury = current_report(daily, league, day, dt.datetime.now(dt.UTC))
        info["injury_report_date"] = injury["date"] if injury else None
        try:
            study = run_trial(
                daily, dest, model_dir, league, day, rows, history, payload.get("app", []), matched
            )
            if study is not None:
                info["season_trial"] = study
        except (KeyError, ValueError, TypeError, OSError, AttributeError, RuntimeError) as exc:
            warnings.append([league, "season_trial", type(exc).__name__])
        try:
            player_trial.issue(daily, model_dir, league, payload["observations"], history, rows, model_sha)
            info["player_trial"] = player_trial.evaluate(daily, league, rows)
        except (KeyError, ValueError, TypeError, OSError, AttributeError, RuntimeError) as exc:
            warnings.append([league, "player_trial", type(exc).__name__])
        try:
            development = development_trial.run(
                daily, dest, model_dir, league, day, rows, history, missing, schedule
            )
            if development is not None:
                info["development_trial"] = development
        except (KeyError, ValueError, TypeError, OSError, AttributeError, RuntimeError) as exc:
            warnings.append([league, "development_trial", type(exc).__name__])
        if league == "nhl":
            try:
                strength = strength_trial.run(daily, dest, model_dir, day, rows, history, missing, schedule)
                if strength is not None:
                    info["strength_trial"] = strength
            except (KeyError, ValueError, TypeError, OSError, AttributeError, RuntimeError) as exc:
                warnings.append([league, "strength_trial", type(exc).__name__])
            try:
                rating = elo_trial.run(daily, dest, model_dir, day, rows, history, missing, schedule)
                if rating is not None:
                    info["elo_trial"] = rating
            except (
                KeyError,
                ValueError,
                TypeError,
                OSError,
                AttributeError,
                RuntimeError,
                ArithmeticError,
            ) as exc:
                warnings.append([league, "elo_trial", type(exc).__name__])
        if league == "whl":
            try:
                goal = goal_trial.run(daily, dest, model_dir, day, rows, history, missing, schedule)
                if goal is not None:
                    info["goal_trial"] = goal
            except (
                KeyError,
                ValueError,
                TypeError,
                OSError,
                AttributeError,
                RuntimeError,
                ArithmeticError,
            ) as exc:
                warnings.append([league, "goal_trial", type(exc).__name__])
        try:
            study = pregame_trial.run(daily, dest, model_dir, league, day, rows, history, missing, schedule)
            if study is not None:
                info["pregame_trial"] = study
        except (
            KeyError,
            ValueError,
            TypeError,
            OSError,
            AttributeError,
            RuntimeError,
            ArithmeticError,
        ) as exc:
            warnings.append([league, "pregame_trial", type(exc).__name__])
        info["player_games"] = len(list((daily / "players" / league).glob("*.json")))
        report["leagues"][league] = info
    report["both_leagues_ready_for_review"] = all(
        info["lineup_review"]["status"] == "ready_for_review" for info in report["leagues"].values()
    )
    digest = preserve(daily / "reports", report)
    status = {**report, "asof": payload["asof"], "digest": digest}
    atomic(daily / "latest.json", encoded(status))
    atomic(daily / f"{day}.json", encoded(status))
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--through", required=True, type=dt.date.fromisoformat)
    args = parser.parse_args()
    os.umask(0o077)
    result = run(args.root, args.through, json.load(sys.stdin), dt.datetime.now(dt.UTC))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
