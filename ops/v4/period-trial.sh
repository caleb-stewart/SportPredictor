#!/usr/bin/env bash
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$HOME/sportpredictor"
sudo -n docker compose exec -T -e PGOPTIONS='-c default_transaction_read_only=on' api python - <<'PY' | (cd "$release" && /usr/bin/python3 -B -m scripts.nhl_period_trial)
import json
from db.session import SessionLocal
from sqlalchemy import text

with SessionLocal() as db:
    rows = db.execute(text("""
      SELECT game_id, league_id, home_team_id, away_team_id, game_date, scheduled_time_utc, status,
             home_goal_count, away_goal_count, provider_final, provider_pending_final,
             scorebar_snapshot->'_team_stats'->>'complete'='true' AS verified_stats,
             scorebar_snapshot->'periodDescriptor'->>'periodType' AS ending
      FROM chl_games
      WHERE league_id=4 AND game_date > '2026-12-14' AND game_date < '2027-07-01'
        AND season_name LIKE '%Regular Season'
      ORDER BY game_date, game_id
    """)).mappings()
    print(json.dumps([dict(row) for row in rows], default=str))
PY
