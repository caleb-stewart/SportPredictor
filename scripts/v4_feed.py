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


def late_rows(rows, requested, now):
    return [
        r
        for r in rows
        if r["scheduled_time_utc"]
        and 15 < (r["scheduled_time_utc"] - now).total_seconds() <= 150
        and ("nhl" if r["league_id"] == 4 else "whl") + "-" + str(r["game_id"]) in requested
    ]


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
                summary = data["GC"]["Gamesummary"]
                if str(summary["meta"]["started"]) != "0":
                    time.sleep(1)
                    continue
                roster = whl_lineup(row, summary)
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


class StarterPending(ValueError):
    """The score is final but the official starter fields are not complete."""


def normalize(game, data):
    gid = game["game_id"]
    nhl = game["league_id"] == 4
    meta = data if nhl else data["meta"]
    date = meta["gameDate" if nhl else "date_played"]
    final = meta["gameState"] in ("FINAL", "OFF") if nhl else str(meta["final"]) == "1"
    if int(meta["id"]) != gid or date != game["game_date"] or not final:
        raise ValueError("Unconfirmed result")
    result = {
        "game_id": gid,
        "game_date": date,
        "league": "nhl" if nhl else "whl",
        "retrieved": dt.datetime.now(dt.UTC).isoformat(),
    }
    for side, whl in (("home", "home"), ("away", "visiting")):
        if nhl:
            team = meta[side + "Team"]
            tid, score = team["id"], team["score"]
            lineup = data["playerByGameStats"][side + "Team"]
            skaters = lineup["forwards"] + lineup["defense"]
            label = team["commonName"]["default"]
        else:
            tid, score = int(meta[whl + "_team"]), int(meta[whl + "_goal_count"])
            lineup = data[("home" if side == "home" else "visitor") + "_team_lineup"]
            skaters = lineup["players"]
            label = game.get(side + "_team")
        if tid != game[side + "_team_id"] or score != game[side + "_goal_count"]:
            raise ValueError("Team or result mismatch")
        # NHL gameState=FINAL can precede publication of goalie starter flags.
        # Never freeze an early box with all goalies marked as backups.
        starter_key = "starter" if nhl else "start"
        if any(g.get(starter_key) is None for g in lineup["goalies"]):
            raise StarterPending("Missing starter marker")
        team = {"id": tid, "label": label, "skaters": [], "goalies": []}
        for group, players in (("skaters", skaters), ("goalies", lineup["goalies"])):
            for p in players:
                item = {
                    "id": int(p["playerId" if nhl else "player_id"]),
                    "jersey": int(p["sweaterNumber" if nhl else "jersey_number"]),
                    "name": p["name"]["default"] if nhl else p["first_name"] + " " + p["last_name"],
                }
                if group == "goalies":
                    item.update(
                        starter=p["starter"] is True if nhl else str(p["start"]) == "1",
                        shots=int(p.get("shotsAgainst" if nhl else "shots_against") or 0),
                        saves=int(p.get("saves") or 0),
                    )
                else:
                    item.update(goals=int(p["goals"]), assists=int(p["assists"]))
                team[group].append(item)
        if len(team["skaters"]) < 12 or not team["goalies"]:
            raise ValueError("Incomplete lineup")
        if sum(g["starter"] for g in team["goalies"]) != 1:
            raise StarterPending("Expected one starter per side")
        result[side] = team
    return result


def request_game(client, game):
    gid = int(game["game_id"])
    if game["league_id"] == 4:
        return client.get(f"https://api-web.nhle.com/v1/gamecenter/{gid}/boxscore").raise_for_status().json()
    from core.config import settings
    from services.data_backend import hockeytech_api_key_for_league

    params = {
        "client_code": "whl",
        "lang_code": "en",
        "fmt": "json",
        "feed": "gc",
        "tab": "gamesummary",
        "game_id": gid,
        "key": hockeytech_api_key_for_league("whl"),
    }
    return (
        client.get(settings.hockeytech_base_url, params=params).raise_for_status().json()["GC"]["Gamesummary"]
    )


def recent_players(rows, known, cooldowns, client, errors, *, limit=4, deadline=None):
    records = []
    for key in list(cooldowns):
        if key.startswith("box-") and cooldowns[key] <= time.time():
            del cooldowns[key]
    # Fill a small batch from newest confirmed results for each league.
    for league_id, league in [(1, "whl"), (4, "nhl")]:
        if cooldowns.get(league, 0) > time.time():
            continue
        games = [
            r
            for r in reversed(rows)
            if r["league_id"] == league_id
            and r["provider_final"]
            and not r["provider_pending_final"]
            and r["game_id"] not in known
            and f"box-{league}-{r['game_id']}" not in cooldowns
            and r["home_goal_count"] is not None
            and r["away_goal_count"] is not None
            and r["home_goal_count"] != r["away_goal_count"]
        ]
        for game in games[:limit]:
            if deadline is not None and time.time() >= deadline:
                return records
            gid = game["game_id"]
            try:
                game = {**game, "game_date": str(game["game_date"])}
                records.append(normalize(game, request_game(client, game)))
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                if code == 404:
                    cooldowns[f"box-{league}-{gid}"] = time.time() + 21600
                    errors.append([league, gid, code])
                    time.sleep(1)
                    continue
                cooldowns[league] = max(
                    retry_time(exc.response), time.time() + (86400 if code in (401, 403) else 1800)
                )
                errors.append([league, gid, code])
                break
            except httpx.RequestError:
                cooldowns[league] = time.time() + 1800
                errors.append([league, gid, "transport"])
                break
            except StarterPending:
                # Retry this box independently. Leave provider rate limits intact.
                cooldowns[f"box-{league}-{gid}"] = time.time() + 3600
                errors.append([league, gid, "starter_pending"])
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                cooldowns[f"box-{league}-{gid}"] = time.time() + 21600
                errors.append([league, gid, type(exc).__name__])
            time.sleep(1)
    return records


def app_picks(db):
    """Only current WHL ensemble picks for unscored, future games. IDs in records are local."""
    from sqlalchemy import text

    from services.predictor import get_model_status

    status = get_model_status(league_code="whl")
    if not status.get("active"):
        return []
    sql = """
    SELECT p.game_id, p.model_version, g.home_team_id, g.away_team_id,
           MAX(p.prediction_date) AS predicted, g.scheduled_time_utc AS scheduled,
           MIN(p.ensemble_home_team_probability)::float AS probability,
           BOOL_AND(p.ensemble_predicted_winner_id=p.home_team_id) AS home_pick
    FROM chl_prediction_records p JOIN chl_games g USING (league_id, game_id)
    JOIN chl_teams h ON p.home_team_id=h.id AND h.league_id=g.league_id AND h.hockeytech_id=g.home_team_id
    JOIN chl_teams a ON p.away_team_id=a.id AND a.league_id=g.league_id AND a.hockeytech_id=g.away_team_id
    WHERE p.league_id=1 AND p.model_version=:version
      AND g.scheduled_time_utc > now() AND g.scheduled_time_utc < now() + interval '36 hours'
      AND g.home_goal_count IS NULL AND g.away_goal_count IS NULL
      AND NOT COALESCE(g.provider_final,false) AND NOT COALESCE(g.provider_pending_final,false)
    GROUP BY p.game_id,p.model_version,g.home_team_id,g.away_team_id,g.scheduled_time_utc
    HAVING COUNT(p.prediction_date)=COUNT(*) AND MAX(p.prediction_date)<=now()
      AND COUNT(p.ensemble_home_team_probability)=COUNT(*)
      AND COUNT(DISTINCT p.ensemble_home_team_probability)=1
      AND COUNT(p.ensemble_predicted_winner_id)=COUNT(*)
      AND COUNT(DISTINCT p.ensemble_predicted_winner_id)=1
      AND BOOL_AND(p.ensemble_predicted_winner_id IN (p.home_team_id,p.away_team_id))
    """
    return [dict(r) for r in db.execute(text(sql), {"version": status["model_version"]}).mappings()]


def main():
    logging.disable(logging.CRITICAL)
    from sqlalchemy import text
    from sqlalchemy.exc import SQLAlchemyError

    from db.session import SessionLocal

    late = set(sys.argv[4].split()) if len(sys.argv) > 4 else set()
    app_error = None
    with SessionLocal() as db:
        db.execute(text("SET TRANSACTION READ ONLY"))
        rows = [
            dict(r) for r in db.execute(text(SQL), {"through": dt.date.fromisoformat(sys.argv[1])}).mappings()
        ]
        try:
            app = [] if late else app_picks(db)
        except (SQLAlchemyError, OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
            # The optional app comparison must not interrupt lineup collection.
            app, app_error = [], type(exc).__name__
    cooldowns = json.loads(sys.argv[2])
    with httpx.Client(timeout=10) as client:
        targets = late_rows(rows, late, dt.datetime.now(dt.UTC)) if late else rows
        observations, errors = observe(targets, cooldowns, client)
        if app_error:
            errors.append(["app", app_error])
        known = {int(i) for i in sys.argv[3].split() if i} if len(sys.argv) > 3 else set()
        records = (
            recent_players(rows, known, cooldowns, client, errors) if len(sys.argv) > 3 and not late else []
        )
    print(
        json.dumps(
            {
                "asof": dt.datetime.now(dt.UTC).isoformat(),
                "games": rows,
                "late": sorted(late),
                "app": app,
                "observations": observations,
                "players": records,
                "cooldowns": cooldowns,
                "lineup_errors": errors,
            },
            default=str,
            allow_nan=False,
        )
    )


def historical_batch():
    logging.disable(logging.CRITICAL)
    rows, cooldowns, deadline = json.loads(sys.argv[2])
    errors = []
    with httpx.Client(timeout=8) as client:
        records = recent_players(rows, set(), cooldowns, client, errors, limit=18, deadline=deadline)
    print(json.dumps({"players": records, "errors": errors, "cooldowns": cooldowns}, allow_nan=False))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--historical"]:
        historical_batch()
    else:
        main()
