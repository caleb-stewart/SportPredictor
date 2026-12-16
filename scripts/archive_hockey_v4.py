"""Private offline V4 inputs. One writer per provider, resumable at page boundaries."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import gzip
import hashlib
import io
import json
import os
import random
import time
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx

GOALIES = "https://api.nhle.com/stats/rest/en/goalie/summary"
MONEYPUCK = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def retry_delay(value, attempt):
    delay = 2 ** (attempt + 2) + random.random()
    if value:
        try:
            delay = max(delay, float(value))
        except ValueError:
            try:
                delay = max(delay, parsedate_to_datetime(value).timestamp() - time.time())
            except (TypeError, ValueError, OverflowError):
                pass
    return delay


class Archive:
    def __init__(self, root, rps=1):
        if not 0 < rps <= 2:
            raise ValueError("Use a request rate above zero and at most two per second")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.floor = 1 / rps
        self.interval = self.floor
        self.hits = self.calls = 0

    def fetch(self, client, url, params, validate):
        request = client.build_request("GET", url, params=params)
        source = str(request.url)
        key = hashlib.sha256(source.encode()).hexdigest()
        manifest = self.root / f"{key}.json"
        with (self.root / "writer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if manifest.exists():
                meta = json.loads(manifest.read_text())
                if meta["source"] != source:
                    raise ValueError("Archive key mismatch")
                data = gzip.decompress((self.root / f"{key}.gz").read_bytes())
                if hashlib.sha256(data).hexdigest() != meta["sha256"]:
                    raise ValueError(f"Corrupt cached response {key}")
                self.hits += 1
                return validate(data)
            cooldown = self.root / "next-request"
            for attempt in range(4):
                remaining = float(cooldown.read_text()) - time.time() if cooldown.exists() else 0
                if remaining > 90:
                    raise RuntimeError(f"Provider cooldown in effect for {remaining:.0f}s. Resume later.")
                if remaining > 0:
                    time.sleep(remaining)
                atomic(cooldown, str(time.time() + self.interval).encode())
                self.calls += 1
                try:
                    response = client.send(request)
                    response.raise_for_status()
                except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                    r = getattr(exc, "response", None)
                    if r is not None and r.status_code not in (408, 429, 500, 502, 503, 504):
                        raise
                    self.interval = max(self.floor, min(30, self.interval * 2))
                    delay = max(
                        self.interval,
                        retry_delay(r.headers.get("Retry-After") if r is not None else None, attempt),
                    )
                    atomic(cooldown, str(time.time() + delay).encode())
                    if attempt == 3:
                        raise
                    continue
                data = response.content
                result = validate(data)
                meta = {
                    "source": source,
                    "retrieved": dt.datetime.now(dt.UTC).isoformat(),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "bytes": len(data),
                }
                atomic(self.root / f"{key}.gz", gzip.compress(data, compresslevel=3, mtime=0))
                atomic(manifest, json.dumps(meta, sort_keys=True).encode())
                return result
        raise RuntimeError("Request failed")


def season(archive, client, year, through):
    expr = f"seasonId={year * 10001 + 1} and gameTypeId=2"
    if year == through.year - int(through.month < 7):
        expr += f' and gameDate<="{through}"'
    sort = json.dumps([{"property": field, "direction": "ASC"} for field in ("gameId", "playerId")])
    rows = []
    total = None
    seen = set()
    while total is None or len(rows) < total:
        params = {
            "isGame": "true",
            "isAggregate": "false",
            "cayenneExp": expr,
            "sort": sort,
            "limit": 100,
            "start": len(rows),
        }

        def validate(data, total=total):
            payload = json.loads(data)
            page = payload["data"]
            if (
                not page
                or (total is not None and total != payload["total"])
                or len(rows) + len(page) > payload["total"]
            ):
                raise ValueError(f"Inconsistent goalie page for {year}")
            for row in page:
                pair = row["gameId"], row["playerId"]
                if (
                    pair in seen
                    or pair[0] // 10000 != year * 100 + 2
                    or row["homeRoad"] not in ("H", "R")
                    or row["gamesStarted"] not in (0, 1)
                    or min(row["shotsAgainst"], row["saves"], row["goalsAgainst"]) < 0
                    or dt.date.fromisoformat(row["gameDate"]) > through
                ):
                    raise ValueError(f"Invalid goalie record {pair}")
                seen.add(pair)
            return page, payload["total"]

        page, total = archive.fetch(client, GOALIES, params, validate)
        rows.extend(page)
    return rows


def team_file(data):
    # The listed MoneyPuck team export uses unquoted, comma-separated fields.
    stream = io.BytesIO(data)
    header = stream.readline().strip().split(b",")
    if not {b"gameId", b"home_or_away", b"situation", b"xGoalsFor", b"xGoalsAgainst"} <= set(header):
        raise ValueError("Invalid MoneyPuck.com team file")
    count = 0
    for line in stream:
        if line.count(b",") != len(header) - 1:
            raise ValueError("Incomplete MoneyPuck.com record")
        count += 1
    if not count or count % 10:
        raise ValueError("Expected five situations per side in MoneyPuck.com download")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--through", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--first", type=int, default=2007)
    parser.add_argument("--rps", type=float, default=1.0)
    parser.add_argument("--source", choices=["nhl", "moneypuck"], required=True)
    args = parser.parse_args()
    os.umask(0o077)
    base = args.root / "archive" / args.source
    if args.source == "moneypuck":
        base = base / args.through.isoformat()
    archive = Archive(base, args.rps)
    output = args.root / "snapshots" / args.through.isoformat()
    output.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=90) as client:
        if args.source == "nhl":
            for year in range(args.through.year - int(args.through.month < 7), args.first - 1, -1):
                rows = season(archive, client, year, args.through)
                path = output / f"goalies-{year}.json.gz"
                atomic(path, gzip.compress(json.dumps(rows, sort_keys=True).encode(), mtime=0))
                print(year, len(rows), "requests", archive.calls, "cached", archive.hits, flush=True)
        else:
            data = archive.fetch(client, MONEYPUCK, None, team_file)
            atomic(output / "moneypuck.csv.gz", gzip.compress(data, compresslevel=3, mtime=0))
            print("MoneyPuck.com", len(data), "requests", archive.calls, "cached", archive.hits)


if __name__ == "__main__":
    main()
