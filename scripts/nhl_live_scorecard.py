"""Measure private receipt coverage and pregame forecasts returned by the live website."""
import datetime as dt
import hashlib
import http.client
import json
import os
from pathlib import Path
import sys

from scripts.nhl_consensus import BEGIN, END, MODEL, SPEC, VERSION, aligned, save, stamp, start
from scripts.nhl_period_trial import confirmed

FIRST = stamp("2026-12-19T00:00:00Z")
ACTIVATED = stamp("2026-12-19T00:56:04.903532Z")
PATH = "/api/leagues/nhl/predictions/next-slate"


def receipt(daily, row):
    path = daily / "online-picks" / f"nhl-{row['game_id']}.json"
    try:
        pick = json.loads(path.read_bytes())
        p = pick["probabilities"]["likelihood"]
        if (pick["model"] == MODEL and pick["spec"] == SPEC and pick["league_id"] == 4
                and aligned(pick, row) and pick["features_through"] < row["game_date"]
                and stamp(pick["issued"]) >= start(row) - dt.timedelta(hours=36)
                and type(p) in (int, float) and 0 < p < 1):
            return pick
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return None


def matches(row, record, item, observed):
    try:
        pick = item["model_pick"]
        p = record["probabilities"]["likelihood"]
        return (item["league_code"] == "nhl" and item["game_id"] == row["game_id"]
                and item["game_date"] == row["game_date"] and start(item) == start(row)
                and all(item[k+"_team"]["provider_team_id"] == row[k+"_team_id"] for k in ("home", "away"))
                and pick["method"] == "likelihood" and pick["version"] == VERSION
                and pick["features_through"] == record["features_through"]
                and pick["home_probability"] == p and pick["winner_side"] == ("home" if p >= .5 else "away")
                and stamp(pick["issued"]) == stamp(record["issued"]) <= observed
                and BEGIN - dt.timedelta(hours=36) <= observed <= start(row) - dt.timedelta(minutes=10)
                and item["resolution_state"] == "scheduled" and not item["is_final"]
                and not item.get("provider_pending_final") and not item.get("provider_final")
                and item.get("final_score") in (None, {"home": None, "away": None}))
    except (ValueError, KeyError, TypeError):
        return False


def fetch():
    conn = http.client.HTTPConnection("127.0.0.1", 8181, timeout=10)
    try:
        conn.request("GET", PATH, headers={"Host": "docker-ubuntu.tail0da2aa.ts.net"})
        response = conn.getresponse()
        if (response.status != 200 or response.getheader("X-Data-Source") != "live"
                or response.getheader("X-League-Cache") in ("STALE", "UPDATING")):
            raise ValueError("No live response")
        return response.read(2_000_000)
    finally:
        conn.close()


def witnessed(folder, row, record):
    try:
        obj = json.loads((folder / f"web-{row['game_id']}.json").read_bytes())
        return matches(row, record, obj["item"], stamp(obj["observed"]))
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False


def grade(daily, folder, rows, since, public=False):
    missing, pending = [], []
    total = correct = 0
    brier = 0.
    for row in rows:
        if start(row) < since:
            continue
        if not confirmed(row):
            if row["provider_final"] or row["provider_pending_final"]:
                pending.append(row["game_id"])
            continue
        total += 1
        record = receipt(daily, row)
        if not record or (public and not witnessed(folder, row, record)):
            missing.append(row["game_id"])
            continue
        p = record["probabilities"]["likelihood"]
        won = row["home_goal_count"] > row["away_goal_count"]
        correct += int((p >= .5) == won)
        brier += (p - won)**2
    covered = total - len(missing)
    return dict(since=since.isoformat(), verified_finals=total, covered=covered, missing=missing,
                awaiting_verification=pending, correct=correct, accuracy=correct/total if total else None,
                brier_on_covered=brier/covered if covered else None,
                shortfall=max(0, (62*total + 99)//100 - correct) if total else None)


def observe(daily, folder, rows, raw, observed):
    items = json.loads(raw)["games"]
    games = {item["game_id"]: item for item in items}
    if len(games) != len(items):
        raise ValueError("Duplicate API game")
    digest = hashlib.sha256(raw).hexdigest()
    for row in rows:
        gid = row["game_id"]
        path = folder / f"web-{gid}.json"
        if (gid not in games or path.exists() or start(row) < BEGIN or row["provider_final"]
                or row["provider_pending_final"] or row["status"] not in ("Scheduled", "Pre-game")
                or any(row[k+"_goal_count"] is not None for k in ("home", "away"))):
            continue
        record = receipt(daily, row)
        if record and matches(row, record, games[gid], observed):
            save(path, dict(observed=observed.isoformat(), response_sha256=digest, item=games[gid]))


def run(daily, raw):
    folder = daily / "nhl-live-scorecard"
    folder.mkdir(exist_ok=True)
    rows = json.loads(raw)
    if (not rows or len({g["game_id"] for g in rows}) != len(rows)
            or any(r["league_id"] != 4 or not "2026-12-14" < r["game_date"] < END for r in rows)):
        raise ValueError("Invalid regular season schedule")
    undated = [r["game_id"] for r in rows if not r["scheduled_time_utc"]]
    if any(confirmed(r) and not r["scheduled_time_utc"] for r in rows):
        raise ValueError("Verified final without a start")
    rows = [r for r in rows if r["scheduled_time_utc"]]
    error = None
    try:
        data = fetch()
        observe(daily, folder, rows, data, dt.datetime.now(dt.UTC))
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as exc:
        error = type(exc).__name__
    now = dt.datetime.now(dt.UTC)
    due = [r["game_id"] for r in rows if start(r) >= BEGIN and 600 <= (start(r)-now).total_seconds() <= 4200
           and not witnessed(folder, r, receipt(daily, r))]
    summary = dict(version=VERSION, asof=now.isoformat(), api_error=error, pending_web=due, undated=undated,
                   web_records=len(list(folder.glob("web-*.json"))), schedule_sha256=hashlib.sha256(raw).hexdigest(),
                   private=grade(daily, folder, rows, FIRST), after_activation=grade(daily, folder, rows, ACTIVATED),
                   observed_on_api=grade(daily, folder, rows, BEGIN, public=True))
    save(folder / "latest.json", summary, True)
    print(json.dumps(summary))
    if error:
        raise RuntimeError("No valid API observation")


if __name__ == "__main__":
    os.umask(0o077)
    run(Path.home() / ".local/share/sportpredictor/v4/daily/20261214", sys.stdin.buffer.read())
