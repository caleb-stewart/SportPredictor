"""Read-only Home Lab export. Standalone so HockeyTech credentials stay in the API."""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import sys
import time
from email.utils import parsedate_to_datetime

import httpx

SQL = """
SELECT league_id, game_id, season_id, game_date, home_team_id, away_team_id, scheduled_time_utc,
 provider_final, provider_pending_final, home_goal_count, away_goal_count,
 home_shots_on_goal_total, away_shots_on_goal_total,
 home_power_play_percentage::float, away_power_play_percentage::float,
 home_faceoff_win_percentage::float, away_faceoff_win_percentage::float,
 COALESCE(scorebar_snapshot->'_team_stats'->>'complete'='true', false) AS verified_stats
FROM chl_games WHERE league_id IN (1,4) AND season_name LIKE '%Regular Season'
AND game_date > :through AND game_date <= CURRENT_DATE + 2
ORDER BY scheduled_time_utc, game_id
"""


def whl_lineup(row, summary):
    meta = summary["meta"]
    if (
        str(meta["started"]) != "0"
        or str(meta["final"]) != "0"
        or str(meta["pending_final"]) == "1"
        or int(meta["id"]) != row["game_id"]
        or str(meta["date_played"]) != str(row["game_date"])
        or int(meta["home_team"]) != row["home_team_id"]
        or int(meta["visiting_team"]) != row["away_team_id"]
    ):
        raise ValueError("WHL fixture mismatch or game underway")
    result = {}
    for side, key in (("home", "home_team_lineup"), ("away", "visitor_team_lineup")):
        lineup = summary.get(key) or {}
        result[side] = [
            {
                "player": int(p["player_id"]),
                "position": p["position_str"],
                "starter": str(p["start"]) == "1",
                "scratch": False,
            }
            for p in lineup.get("goalies", []) + lineup.get("players", [])
        ]
    return result


def nhl_lineup(row, game, report):
    if (
        game["id"] != row["game_id"]
        or game["gameDate"] != str(row["game_date"])
        or game["gameState"] not in ("FUT", "PRE")
        or game["gameScheduleState"] != "OK"
        or game.get("plays")
        or dt.datetime.fromisoformat(game["startTimeUTC"]) != row["scheduled_time_utc"]
        or any(game[s + "Team"]["id"] != row[s + "_team_id"] for s in ("away", "home"))
    ):
        raise ValueError("NHL fixture mismatch or game underway")
    # The official Club Playing Roster marks starters in bold. Never infer
    # the starter from roster ordering. Resolve jersey numbers within team.
    if (
        f"Game {str(row['game_id'])[-4:]}" not in report
        or "Starting Lineup in Bold" not in report
        or not re.search(r"Start(?:&nbsp;|\s)*:(?:&nbsp;|\s)*[A-Z]", report)
    ):
        raise ValueError("Missing pregame roster header")
    lookup = {(p["teamId"], int(p["sweaterNumber"])): p["playerId"] for p in game["rosterSpots"]}
    result = {"away": [], "home": []}
    tables = re.split(r"<td[^>]*>Name</td>", report.split('id="HeadCoaches"')[0])[1:]
    if len(tables) not in (2, 4):
        raise ValueError("Unrecognized roster layout")
    for idx, table in enumerate(tables):
        side = ("away", "home")[idx % 2]
        team = row[side + "_team_id"]
        for attrs, number, position in re.findall(
            r"<td([^>]*)>(\d+)</td>\s*<td[^>]*>([A-Z]{1,2})</td>", table.split("</table>")[0]
        ):
            result[side].append(
                {
                    "player": lookup.get((team, int(number))),
                    "jersey": int(number),
                    "position": position,
                    "starter": idx < 2 and 'class="bold"' in attrs,
                    "scratch": idx >= 2,
                }
            )
    if not all(result.values()):
        raise ValueError("No NHL playing roster")
    return result


def retry_time(response):
    after = response.headers.get("retry-after")
    try:
        return max(time.time() + 1800, time.time() + float(after))
    except (TypeError, ValueError):
        try:
            return max(time.time() + 1800, parsedate_to_datetime(after).timestamp())
        except (TypeError, ValueError, OverflowError):
            return time.time() + 1800


def observe(rows, cooldowns, client):
    from core.config import settings
    from services.data_backend import hockeytech_api_key_for_league

    observations = []
    errors = []
    for row in rows:
        start = row["scheduled_time_utc"]
        if (
            not start
            or row["provider_final"]
            or row["provider_pending_final"]
            or row["home_goal_count"] is not None
            or row["away_goal_count"] is not None
            or not 0 < (start - dt.datetime.now(dt.UTC)).total_seconds() <= 45 * 60
        ):
            continue
        gid = row["game_id"]
        league = {1: "whl", 4: "nhl"}[row["league_id"]]
        if cooldowns.get(league, 0) > time.time():
            continue
        try:
            if league == "whl":
                params = {
                    "client_code": "whl",
                    "fmt": "json",
                    "lang_code": "en",
                    "feed": "gc",
                    "game_id": gid,
                    "tab": "gamesummary",
                    "key": hockeytech_api_key_for_league("whl"),
                }
                data = client.get(settings.hockeytech_base_url, params=params).raise_for_status().json()
                roster = whl_lineup(row, data["GC"]["Gamesummary"])
            else:
                game = (
                    client.get(f"https://api-web.nhle.com/v1/gamecenter/{gid}/play-by-play")
                    .raise_for_status()
                    .json()
                )
                time.sleep(1)
                url = f"https://www.nhl.com/scores/htmlreports/{game['season']}/RO{str(gid)[4:]}.HTM"
                report = client.get(url).raise_for_status().text
                roster = nhl_lineup(row, game, report)
            now = dt.datetime.now(dt.UTC)
            if now < start and any(roster.values()):
                observations.append(
                    {
                        "league": league,
                        "game_id": gid,
                        "observed": now.isoformat(),
                        "scheduled": start.isoformat(),
                        "home_team_id": row["home_team_id"],
                        "away_team_id": row["away_team_id"],
                        "roster": roster,
                    }
                )
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            if code != 404:
                cooldowns[league] = retry_time(exc.response)
                if code in (401, 403):
                    cooldowns[league] = max(cooldowns[league], time.time() + 86400)
            errors.append([league, gid, code])
        except (httpx.RequestError, ValueError, KeyError, TypeError, AttributeError) as exc:
            # URLs can contain credentials. Export only a sanitized failure class.
            errors.append([league, gid, type(exc).__name__])
            if isinstance(exc, httpx.RequestError):
                cooldowns[league] = time.time() + 1800
        time.sleep(1)
    return observations, errors


def main():
    logging.disable(logging.CRITICAL)
    from sqlalchemy import text

    from db.session import SessionLocal

    with SessionLocal() as db:
        db.execute(text("SET TRANSACTION READ ONLY"))
        rows = [
            dict(r) for r in db.execute(text(SQL), {"through": dt.date.fromisoformat(sys.argv[1])}).mappings()
        ]
    cooldowns = json.loads(sys.argv[2])
    with httpx.Client(timeout=10) as client:
        observations, errors = observe(rows, cooldowns, client)
    print(
        json.dumps(
            {
                "asof": dt.datetime.now(dt.UTC).isoformat(),
                "games": rows,
                "observations": observations,
                "cooldowns": cooldowns,
                "lineup_errors": errors,
            },
            default=str,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
