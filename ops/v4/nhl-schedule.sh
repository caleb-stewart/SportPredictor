#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/sportpredictor"
sudo -n docker compose exec -T -e PGOPTIONS='-c default_transaction_read_only=on' api python - "${1:-standard}" <<'PY'
import json
import sys
from db.session import SessionLocal
from sqlalchemy import text

extra = ""
cutoff = "2026-12-14"
if sys.argv[1] in ("penalty-audit", "penalty"):
    if sys.argv[1] == "penalty-audit":
        cutoff = "2026-07-01"
    extra = """,
        scorebar_snapshot->'homeTeam'->>'abbrev' AS home_code,
        scorebar_snapshot->'awayTeam'->>'abbrev' AS away_code,
        scorebar_snapshot->'summary'->'penalties' AS penalties"""
if sys.argv[1] == "expanded":
    extra = """, season_id, home_shots_on_goal_total, away_shots_on_goal_total,
        scorebar_snapshot->'homeTeam'->>'abbrev' AS home_code,
        scorebar_snapshot->'awayTeam'->>'abbrev' AS away_code"""
with SessionLocal() as db:
    rows = db.execute(text(f"""
      SELECT game_id, league_id, home_team_id, away_team_id, game_date, scheduled_time_utc, status,
             home_goal_count, away_goal_count, provider_final, provider_pending_final,
             scorebar_snapshot->'_team_stats'->>'complete'='true' AS verified_stats,
             scorebar_snapshot->'periodDescriptor'->>'periodType' AS ending{extra}
      FROM chl_games
      WHERE league_id=4 AND game_date > CAST(:cutoff AS date) AND game_date < '2027-07-01'
        AND season_name LIKE '%Regular Season'
      ORDER BY game_date, game_id
    """), {"cutoff": cutoff}).mappings()
    print(json.dumps([dict(row) for row in rows], default=str))
PY
