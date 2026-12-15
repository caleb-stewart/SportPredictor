"""Backfill completed 32-team NHL regular seasons from official league reports."""

from __future__ import annotations

import argparse
import json

from db.session import SessionLocal
from scripts._cli_utils import configure_script_logging
from services.nhl_client import NhlClientError
from services.nhl_ingest import NhlIngestError
from services.nhl_seasons import import_nhl_regular_season


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("season_start", type=int, nargs="+", help="Starting year, for example 2025 for 2025–26.")
    parser.add_argument("--dry-run", action="store_true", help="Verify source coverage without writing to PostgreSQL.")
    args = parser.parse_args()
    configure_script_logging("INFO", quiet_http_clients=True)
    for season_start in args.season_start:
        try:
            with SessionLocal() as db:
                result = import_nhl_regular_season(db, season_start, dry_run=args.dry_run)
        except (NhlClientError, NhlIngestError) as exc:
            raise SystemExit(f"NHL season {season_start} import failed: {exc}") from exc
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
