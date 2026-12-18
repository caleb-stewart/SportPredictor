"""Warm common anonymous views and flag failures even when fallback data is available."""
import argparse
import http.client
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from api import league_store


def fetch(path):
    conn = http.client.HTTPConnection("127.0.0.1", 8181, timeout=10)
    try:
        conn.request("GET", "/api" + path, headers={"Host": "docker-ubuntu.tail0da2aa.ts.net"})
        response = conn.getresponse()
        if (response.status != 200 or response.getheader("X-Data-Source") != "live"
                or response.getheader("X-League-Cache") in {"STALE", "UPDATING"}):
            raise RuntimeError(f"Unavailable or stale data, status {response.status}")
        return response.getheader("X-Data-As-Of"), response.read(league_store.LIMIT + 1)
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-to", type=Path)
    args = parser.parse_args()
    failed = []
    for key in league_store.READS:
        path = league_store.request_uri(key)
        try:
            timestamp, body = fetch(path)
            if args.save_to:
                league_store.save(args.save_to, key, timestamp, body)
            elif not league_store.valid(key, body):
                raise ValueError("Missing expected league data")
        except (ValueError, RuntimeError, OSError, KeyError, TypeError, http.client.HTTPException) as error:
            failed.append(path)
            print(path, type(error).__name__, str(error)[:120], file=sys.stderr)
    total = len(league_store.READS)
    print(f"{total - len(failed)}/{total} hockey reads healthy")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
