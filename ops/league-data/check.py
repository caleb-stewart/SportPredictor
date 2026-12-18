"""Warm the normal anonymous views and flag failures even when fallback data is available."""
import http.client
import json
import sys


def fetch(path):
    conn = http.client.HTTPConnection("127.0.0.1", 8181, timeout=10)
    try:
        conn.request("GET", "/api/leagues" + path, headers={"Host": "docker-ubuntu.tail0da2aa.ts.net"})
        response = conn.getresponse()
        if (response.status != 200 or response.getheader("X-Data-Source") != "live"
                or response.getheader("X-League-Cache") in {"STALE", "UPDATING"}):
            raise RuntimeError(f"Unavailable or stale data, status {response.status}")
        return json.loads(response.read())
    finally:
        conn.close()


def main():
    failed = []
    endpoints = [("", lambda d: {"whl", "nhl"} <= {row["code"] for row in d})]
    for code in ("whl", "nhl"):
        def slate(d, league=code):
            games = d["games"] or (d["recent_results"] or {}).get("games", [])
            return games and all(g["league_code"] == league for g in games)

        def scores(d, league=code):
            return d["items"] and all(
                day["games"] and all(g["league_code"] == league and g["is_final"] for g in day["games"])
                for day in d["items"]
            )

        endpoints.extend([
            (f"/{code}/predictions/next-slate", slate),
            (f"/{code}/predictions/results/by-day?page=1&days_per_page=1", scores),
            (f"/{code}/predictions/results/by-day?page=1&days_per_page=3", scores),
            (f"/{code}/predictions/replays", bool),
            (f"/{code}/teams?active_only=true", bool),
            (f"/{code}/teams/performance?active_only=true", lambda d: bool(d["items"])),
            (f"/{code}/reports/daily?limit=365", lambda d: isinstance(d, list)),
        ])
    for path, check in endpoints:
        try:
            if not check(fetch(path)):
                raise ValueError("Missing expected league data")
        except (ValueError, RuntimeError, OSError, KeyError, TypeError, http.client.HTTPException) as error:
            failed.append(path)
            print(path, type(error).__name__, str(error)[:120], file=sys.stderr)
    print(f"{len(endpoints) - len(failed)}/{len(endpoints)} hockey reads healthy")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
