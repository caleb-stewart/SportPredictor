"""Export regular-season results for offline research without changing the database."""

from __future__ import annotations

import argparse
import datetime as dt
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from db.session import SessionLocal
from services.nhl_client import NhlClient
from services.nhl_seasons import _load_regular_season, _whole_number

COLUMNS = [
    "league_id",
    "game_id",
    "game_date",
    "season_id",
    "home_team_id",
    "away_team_id",
    "home_goal_count",
    "away_goal_count",
    "home_shots_on_goal_total",
    "away_shots_on_goal_total",
    "home_power_play_percentage",
    "away_power_play_percentage",
    "home_faceoff_win_percentage",
    "away_faceoff_win_percentage",
]
# WHL legacy status 4 is a final. Exclude unfinished games even with scores.
QUERY = f"""
SELECT {", ".join(COLUMNS)}
FROM chl_games WHERE season_name LIKE '%Regular Season' AND game_date < :until
AND home_goal_count <> away_goal_count AND (
    (league_id=1 AND provider_final IS NOT FALSE AND (status LIKE 'Final%' OR status='4'))
    OR (league_id=4 AND provider_final AND scorebar_snapshot->'_team_stats'->>'complete'='true')
)
ORDER BY league_id,game_date,game_id
"""


def summary_games(year, rows):
    """Derive score and shots only. Team summary goals exclude shootout decisions."""
    games = defaultdict(dict)
    for row in rows:
        key, side = row["gameId"], row["homeRoad"]
        if key // 10000 != year * 100 + 2 or side in games[key] or side not in ("H", "R"):
            raise ValueError(f"Unexpected or duplicate regular-season row for {key}")
        games[key][side] = row
    if not games:
        raise ValueError(f"Missing season {year}")
    for key, pair in games.items():
        if set(pair) != {"H", "R"}:
            raise ValueError(f"Missing team record for {key}")
        h, a = pair["H"], pair["R"]
        if (
            h["gameDate"] != a["gameDate"]
            or h["teamId"] == a["teamId"]
            or sorted([h["wins"], a["wins"]]) != [0, 1]
        ):
            raise ValueError(f"Inconsistent team records for {key}")
        game = {"league_id": 4, "game_id": key, "game_date": h["gameDate"], "season_id": year * 10001 + 1}
        for side, team, opponent in (("home", h, a), ("away", a, h)):
            if (
                team["goalsFor"] != opponent["goalsAgainst"]
                or team["shotsForPerGame"] != opponent["shotsAgainstPerGame"]
                or team["winsInShootout"] != int(team["wins"] and team["goalsFor"] == team["goalsAgainst"])
            ):
                raise ValueError(f"Mismatched goals, shots or shootout for {key}")
            game[f"{side}_team_id"] = team["teamId"]
            game[f"{side}_goal_count"] = _whole_number(team["goalsFor"]) + team["winsInShootout"]
            game[f"{side}_shots_on_goal_total"] = _whole_number(team["shotsForPerGame"])
        if (game["home_goal_count"] > game["away_goal_count"]) != bool(h["wins"]):
            raise ValueError(f"Winner differs from score for {key}")
        yield game


def season_frame(client, year):
    if year >= 2021:
        games, _, _ = _load_regular_season(client, year)
        frame = pd.DataFrame([dict(game["values"], league_id=4) for game in games], columns=COLUMNS)
        return round_percentages(frame)
    rows = client.get_regular_season_team_report(year * 10001 + 1, "summary")
    return pd.DataFrame(summary_games(year, rows), columns=COLUMNS)


def round_percentages(frame):
    frame[COLUMNS[-4:]] = frame[COLUMNS[-4:]].map(
        lambda x: float(Decimal(str(x)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
    )
    return frame


def whl_finals(games, until):
    """Complete the two evaluation seasons in memory, never upserting provider data."""
    from services.chl_history_ingest import (
        HockeyTechClient,
        _fetch_clock_with_retry,
        _RateLimiter,
        build_clock_game_upsert_values,
        hockeytech_api_key_for_league,
    )

    client = HockeyTechClient(client_code="whl", api_key=hockeytech_api_key_for_league("whl"))
    limiter = _RateLimiter(3)
    known = set(games.loc[games.league_id == 1, "game_id"])
    for sid in (289, 295):
        for row in client.get_schedule_by_season(sid):
            if str(row["final"]) != "1" or row["date_played"] >= until.isoformat():
                continue
            key = int(row["game_id"])
            identity = {
                "game_id": key,
                "game_date": row["date_played"],
                "home_team_id": int(row["home_team"]),
                "away_team_id": int(row["visiting_team"]),
                "home_goal_count": int(row["home_goal_count"]),
                "away_goal_count": int(row["visiting_goal_count"]),
            }
            if key in known:
                yield identity
                continue
            result = _fetch_clock_with_retry(
                client=client, limiter=limiter, game_id=key, season_id=str(sid), retry_max=3
            )
            if not result.clock:
                raise ValueError(f"Missing clock for WHL game {key}")
            values, _ = build_clock_game_upsert_values(row, result.clock, dt.datetime.now(dt.UTC))
            if (
                not all(str(values[k]) == str(v) for k, v in identity.items())
                or not values["home_shots_on_goal_total"]
                or not values["away_shots_on_goal_total"]
                or not values["power_play"]
            ):
                raise ValueError(f"WHL clock and schedule could not verify game {key}")
            values["league_id"] = 1
            yield {key: values[key] for key in COLUMNS}


def supplement_whl(games, rows):
    stored = games[games.league_id == 1].set_index("game_id")
    extra = []
    for row in rows:
        key = row["game_id"]
        if key in stored.index:
            for col, value in row.items():
                if col != "game_id" and str(stored.at[key, col]) != str(value):
                    raise ValueError(f"WHL schedule mismatch for {key} in {col}")
        else:
            extra.append(row)
    if not extra:
        return games
    return pd.concat([games, round_percentages(pd.DataFrame(extra, columns=COLUMNS))], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--until", type=dt.date.fromisoformat, required=True, help="Exclusive date for database results"
    )
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    with SessionLocal() as db:
        games = pd.read_sql(text(QUERY), db.connection(), params={"until": args.until})
    games = supplement_whl(games, whl_finals(games, args.until))
    games.to_csv(args.directory / "games.csv", index=False)
    with NhlClient() as client:
        for year in range(2007, 2023):
            path = args.directory / f"nhl-{year}.csv"
            if not path.exists():
                frame = season_frame(client, year)
                frame.to_csv(path.with_suffix(".tmp"), index=False)
                path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    main()
