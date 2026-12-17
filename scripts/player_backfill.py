"""Bounded historical player imports. Only the existing API process can access provider settings."""

import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BASE_SHA = "c61cf5e072fb5d73927d85bffd4a8e2ddb5281c032c50e513e9949b00c3d3342"
EARLY = {
    "games.csv": BASE_SHA,
    "nhl-2021.csv": "342a471430961b94d3d2bb409087fa3a38a283b8b9ebb8606cba7db5fdf4d8ac",
    "nhl-2022.csv": "93ac39746903de5738659ee0837b26dafdff173b04e4219813f554bc29d719fd",
}
LEAGUES = {1: "whl", 4: "nhl"}


def save(path, value, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    with temp.open("w") as out:
        json.dump(value, out, sort_keys=True, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    if replace:
        temp.replace(path)
    else:
        try:
            os.link(temp, path)
        except FileExistsError:
            pass
        finally:
            temp.unlink()


def select(rows, daily, cooldowns, now, failures=None, folder_name="history"):
    failures = failures or {}
    queue = []
    counts = {}
    for lid, league in LEAGUES.items():
        saved = {
            int(p.stem)
            for folder in (daily / "players", daily / folder_name)
            for p in (folder / league).glob("*.json")
            if p.stem.isdecimal()
        }
        missing = [r for r in rows if r["league_id"] == lid and r["game_id"] not in saved]
        counts[league] = len(missing)
        if cooldowns.get(league, 0) > now or league in failures:
            continue
        queue.extend(
            [
                r
                for r in missing
                if failures.get(str(r["game_id"]), 0) < 3
                and cooldowns.get(f"box-{league}-{r['game_id']}", 0) <= now
            ][-18:]
        )
    return queue, counts


def read_schedule(source, expected, first, last):
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected baseline")
    rows = []
    with source.open() as f:
        for row in csv.DictReader(f):
            if not first <= row["game_date"] <= last:
                continue
            r = {
                k: int(row[k])
                for k in (
                    "league_id",
                    "game_id",
                    "home_team_id",
                    "away_team_id",
                    "home_goal_count",
                    "away_goal_count",
                )
            }
            if r["league_id"] in LEAGUES and r["home_goal_count"] != r["away_goal_count"]:
                rows.append(
                    dict(r, game_date=row["game_date"], provider_final=True, provider_pending_final=False)
                )
    return sorted(rows, key=lambda r: (r["game_date"], r["game_id"]))


def baseline(root, earlier=False):
    directory = root / "baseline"
    if not earlier:
        return read_schedule(directory / "games.csv", BASE_SHA, "2023-07-01", "2026-12-14")
    rows = []
    for name, expected in EARLY.items():
        rows.extend(read_schedule(directory / name, expected, "2021-07-01", "2023-06-30"))
    if len({(g["league_id"], g["game_id"]) for g in rows}) != 4120 or len(rows) != 4120:
        raise ValueError("Unexpected earlier schedule")
    return sorted(rows, key=lambda r: (r["game_date"], r["game_id"]))


def run(root, earlier=False):
    os.umask(0o077)
    daily = root / "daily/20261214"
    cooldown = daily / "cooldowns.json"
    rows = baseline(root, earlier)
    folder = "earlier" if earlier else "history"
    # The live worker runs at minute 05 and every ten minutes thereafter.
    # Only start away from its window. Release the lock before its next run.
    with (root / ".worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        now = time.time()
        until = (300 - now) % 600
        if until < 110 or until > 550 or (earlier and (now % 60) < 23):
            return
        cooldowns = json.loads(cooldown.read_text()) if cooldown.exists() else {}
        status_path = daily / folder / "latest.json"
        failures = json.loads(status_path.read_text()).get("failures", {}) if status_path.exists() else {}
        queue, counts = select(rows, daily, cooldowns, now, failures, folder)
        deadline = now + 46
        if earlier and not (daily / "history/complete.json").exists():
            # The main archive has first claim on each provider and the next minute.
            status = json.loads((daily / "history/latest.json").read_text())
            queue = [g for g in queue if not status["remaining"][LEAGUES[g["league_id"]]]]
            deadline = now - now % 60 + 51
            if deadline <= now:
                return
        result = {"players": [], "errors": [], "cooldowns": cooldowns}
        if queue:
            cmd = [
                "sudo",
                "-n",
                "docker",
                "compose",
                "exec",
                "-T",
                "api",
                "python",
                "-",
                "--historical",
                json.dumps([queue, cooldowns, deadline], separators=(",", ":")),
            ]
            with Path(__file__).with_name("v4_feed.py").open() as script:
                proc = subprocess.run(
                    cmd,
                    check=False,
                    cwd=Path.home() / "sportpredictor",
                    stdin=script,
                    capture_output=True,
                    timeout=85,
                )
            if proc.returncode:
                raise RuntimeError("Historical export failed")
            result = json.loads(proc.stdout)
            save(cooldown, result["cooldowns"], True)
            for league, gid, reason in result["errors"]:
                if reason in (401, 403):
                    failures[league] = "access denied"
                elif reason in (
                    404,
                    "starter_pending",
                    "KeyError",
                    "ValueError",
                    "TypeError",
                    "AttributeError",
                ):
                    failures[str(gid)] = failures.get(str(gid), 0) + 1
            requested = {(LEAGUES[g["league_id"]], g["game_id"]): g for g in queue}
            for game in result["players"]:
                league = game["league"]
                gid = game["game_id"]
                expected = requested.pop((league, gid))
                if game["game_date"] != expected["game_date"] or any(
                    game[s]["id"] != expected[s + "_team_id"] for s in ("home", "away")
                ):
                    raise ValueError("Historical fixture mismatch")
                save(daily / folder / league / f"{gid}.json", game)
                counts[league] -= 1
                failures.pop(str(gid), None)
        status = {
            "asof": dt.datetime.now(dt.UTC).isoformat(),
            "remaining": counts,
            "failures": failures,
            "errors": result["errors"],
            "added": len(result["players"]),
            "source_sha256": EARLY if earlier else BASE_SHA,
        }
        save(status_path, status, True)
        if not any(counts.values()):
            save(daily / folder / "complete.json", status)
        print(json.dumps(status))


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--earlier"]):
        raise SystemExit("Expected --earlier or no arguments")
    run(Path.home() / ".local/share/sportpredictor/v4", earlier=bool(sys.argv[1:]))
