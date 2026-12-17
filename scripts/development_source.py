"""Cache only selected historical skater statistics. Credentials remain inside the API."""

import datetime as dt
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from email.utils import parsedate_to_datetime
from pathlib import Path

WARMUP = {2019: 270, 2020: 273}
WHL = {2021: 275, 2022: 279, 2023: 281, 2024: 285, 2025: 289}


def normalize(row, kind, year):
    whl = kind == "whl"
    pid = int(row["player_id" if whl else "playerId"])
    gp = int(row["games_played" if whl else "gamesPlayed"])
    if pid <= 0 or not 0 <= gp <= 100:
        raise ValueError("Invalid player or games played")
    person = {"id": pid, "gp": gp}
    if kind == "realtime":
        person.update(blocks=int(row["blockedShots"]), takeaways=int(row["takeaways"]))
        if min(person["blocks"], person["takeaways"]) < 0:
            raise ValueError("Invalid defensive stats")
    else:
        birth = str(row["sql_birthdate" if whl else "birthDate"] or "")[:4]
        born = int(birth) if birth.isdecimal() else 0
        person.update(
            born=born if 13 <= year - born <= 50 else None,
            goals=int(row["goals"]),
            assists=int(row["assists"]),
        )
        if min(person["goals"], person["assists"]) < 0:
            raise ValueError("Invalid scoring stats")
    return person


def export_page(kind, year, start):
    import httpx

    if kind == "whl":
        from core.config import settings
        from services.data_backend import hockeytech_api_key_for_league

        url = settings.hockeytech_base_url
        params = {
            "client_code": "whl",
            "lang_code": "en",
            "fmt": "json",
            "feed": "modulekit",
            "view": "skaters",
            "season_id": (WARMUP | WHL)[year],
            "key": hockeytech_api_key_for_league("whl"),
        }
    else:
        if kind not in ("bios", "realtime"):
            raise ValueError("Invalid source")
        url = f"https://api.nhle.com/stats/rest/en/skater/{kind}"
        params = {
            "isAggregate": "true",
            "isGame": "false",
            "cayenneExp": f"seasonId={year * 10001 + 1} and gameTypeId=2",
            "limit": 100,
            "start": start,
            "sort": json.dumps([{"property": "playerId", "direction": "ASC"}]),
        }
    try:
        response = httpx.get(url, params=params, timeout=16)
    except httpx.RequestError:
        return {"error": "transport"}
    if response.status_code != 200:
        return {"error": response.status_code, "retry": response.headers.get("Retry-After")}
    payload = response.json()
    if kind == "whl":
        raw = payload["SiteKit"]["Skaters"]
        total = len(raw)
        if int(payload["SiteKit"]["Parameters"]["season_id"]) != (WARMUP | WHL)[year]:
            raise ValueError("Unexpected skater season")
        raw = [p for p in raw if p["position"] != "G"]
        total = len(raw)
    else:
        raw, total = payload["data"], payload["total"]
    rows = [normalize(p, kind, year) for p in raw]
    return {
        "kind": kind,
        "year": year,
        "start": start,
        "total": total,
        "rows": rows,
        "retrieved": dt.datetime.now(dt.UTC).isoformat(),
    }


def digest(page):
    return hashlib.sha256(json.dumps(page, sort_keys=True).encode()).hexdigest()


def checked(page, kind, year, start):
    ids = [p["id"] for p in page["rows"]]
    if (
        (page["kind"], page["year"], page["start"]) != (kind, year, start)
        or not 400 <= page["total"] <= 1500
        or not ids
        or len(ids) != len(set(ids))
        or start + len(ids) > page["total"]
        or (kind != "whl" and ids != sorted(ids))
        or (kind == "whl" and (start or len(ids) != page["total"]))
    ):
        raise ValueError(f"Invalid {kind} {year} page at {start}")
    return page


def save(path, data, replace=False):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(data, sort_keys=True, allow_nan=False))
    if replace:
        temp.replace(path)
    else:
        try:
            os.link(temp, path)
        finally:
            temp.unlink()


def request(root, kind, year, start):
    league = "whl" if kind == "whl" else "nhl"
    cooldown = root / "daily/20261214/cooldowns.json"
    while True:
        # Leave live checks and the start of each historical batch unobstructed.
        now = time.time()
        if not 26 <= now % 60 < 53 or (300 - now) % 600 < 35:
            time.sleep(1)
            continue
        with (root / ".worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(1)
                continue
            state = json.loads(cooldown.read_text()) if cooldown.exists() else {}
            if state.get(league, 0) > time.time():
                raise RuntimeError(f"{league} provider cooldown is active")
            proc = subprocess.run(
                [
                    "sudo",
                    "-n",
                    "docker",
                    "compose",
                    "exec",
                    "-T",
                    "api",
                    "python",
                    "-",
                    "--page",
                    kind,
                    str(year),
                    str(start),
                ],
                check=False,
                input=Path(__file__).read_bytes(),
                capture_output=True,
                timeout=28,
                cwd=Path.home() / "sportpredictor",
            )
            if proc.returncode:
                raise RuntimeError(f"Cannot normalize {kind} {year} at {start}")
            page = json.loads(proc.stdout)
            if "error" in page:
                code = page["error"]
                delay = 86400 if code in (401, 403) else 1800
                retry = page.get("retry")
                if retry:
                    try:
                        delay = max(delay, float(retry))
                    except ValueError:
                        delay = max(delay, parsedate_to_datetime(retry).timestamp() - time.time())
                state[league] = time.time() + delay
                save(cooldown, state, True)
                raise RuntimeError(f"{league} request stopped ({code}), cooldown saved")
            return page


def collect(root, warmup=False):
    folder = root / "daily/20261214/development-sources"
    folder.mkdir(parents=True, exist_ok=True)
    with (root / ".development.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for kind in ("whl", "bios", "realtime"):
            for year in reversed(WARMUP if warmup else WHL):
                if kind == "realtime" and year < 2023:
                    continue
                seen = set()
                total = None
                while total is None or len(seen) < total:
                    start = len(seen)
                    path = folder / f"{kind}-{year}-{start}.json"
                    cached = path.exists()
                    if cached:
                        packet = json.loads(path.read_text())
                        page = packet["page"]
                        if digest(page) != packet["sha256"]:
                            raise ValueError("Corrupt source")
                    else:
                        page = request(root, kind, year, start)
                    checked(page, kind, year, start)
                    ids = {p["id"] for p in page["rows"]}
                    if total is not None and (page["total"] != total or min(ids) <= max(seen)):
                        raise ValueError("Inconsistent pagination")
                    total = page["total"]
                    seen.update(ids)
                    if not cached:
                        save(path, {"sha256": digest(page), "page": page})
                        time.sleep(1.25)
                print(kind, year, total, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) == 5 and sys.argv[1] == "--page":
        print(json.dumps(export_page(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))))
    elif sys.argv[1:] in ([], ["--warmup"]):
        collect(Path.home() / ".local/share/sportpredictor/v4", warmup=bool(sys.argv[1:]))
    else:
        raise SystemExit("Unexpected source selection")
