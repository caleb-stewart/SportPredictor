"""Fetch only public player statistics from settled games. Run inside the API environment."""

from __future__ import annotations

import datetime as dt
import json
import logging
import sys
import time

import httpx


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


def main():
    logging.disable(logging.CRITICAL)
    with httpx.Client(timeout=15) as client:
        for game in json.loads(sys.argv[1]):
            try:
                row = normalize(game, request_game(client, game))
            except httpx.HTTPStatusError as exc:
                print(
                    json.dumps(
                        {"error": exc.response.status_code, "retry": exc.response.headers.get("retry-after")}
                    ),
                    flush=True,
                )
                break
            except httpx.RequestError:
                print(json.dumps({"error": "transport"}), flush=True)
                break
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                print(json.dumps({"skip": game["game_id"], "reason": type(exc).__name__}), flush=True)
            else:
                print(json.dumps(row), flush=True)
            time.sleep(0.75)


if __name__ == "__main__":
    main()
