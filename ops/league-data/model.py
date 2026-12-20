"""Check or atomically switch the website's model, with automatic rollback."""
import argparse
import datetime as dt
import fcntl
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

import check
from services import model_release

REPORTS = Path(__file__).resolve().parents[3] / "data/reports"


def fetch(path):
    return json.loads(check.fetch(path)[1])


def target(link):
    return link.readlink().name.removesuffix(".json.gz") if link.is_symlink() else "baseline"


def point(link, version):
    if version == "baseline":
        link.unlink(missing_ok=True)
        return
    temp = link.with_name("." + link.name + ".new")
    temp.unlink(missing_ok=True)
    temp.symlink_to(version + ".json.gz")
    temp.replace(link)


def read(directory, version):
    if not model_release.VERSION_PATTERN.fullmatch(version):
        raise ValueError("Invalid version")
    path = directory / (version + ".json.gz")
    return model_release.read(path, directory.name, version)


def preflight(directory, version, current, games):
    league = directory.name
    data = read(directory, version)
    age = dt.datetime.now(dt.UTC) - dt.datetime.fromisoformat(data["generated"])
    if age > dt.timedelta(minutes=30):
        raise ValueError("Candidate producer is stale")
    if current == "baseline":
        with gzip.open(REPORTS / "model-replays/v4.json.gz") as stream:
            before = json.load(stream)[league]
    else:
        before = read(directory, current)["replays"]
    if before.keys() - data["replays"].keys():
        raise ValueError("Candidate loses replay coverage")
    for game in games:
        key = str(game["game_id"])
        if game.get("model_pick") or game.get("model_preview"):
            row = data["picks"].get(key)
            if (not row or row["home_team_id"] != game["home_team"]["provider_team_id"]
                    or row["away_team_id"] != game["away_team"]["provider_team_id"]
                    or row["game_date"] != game["game_date"]
                    or dt.datetime.fromisoformat(row["scheduled_time_utc"]) != dt.datetime.fromisoformat(game["scheduled_time_utc"])):
                raise ValueError(f"Missing or mismatched pick for {key}")
    print(version, len(data["replays"]), "replays,", len(data["picks"]), "pregame picks")
    return data


def verify(league, version, minimum, data):
    # Allow the five-second web cache to expire before checking normal URLs.
    time.sleep(6)
    info = next(item for item in fetch("/leagues") if item["code"] == league)
    base = f"/leagues/{league}/predictions/"
    seasons = fetch(base + "replays")
    games = fetch(base + "next-slate")["games"]
    actual = (info.get("active_model") or {}).get("version", "baseline")
    if actual != version or not seasons:
        raise RuntimeError("Unexpected active version or missing season history")
    if data:
        if any(s["version"] != version for s in seasons) or sum(s["games"] for s in seasons) < minimum:
            raise RuntimeError("Replay verification failed")
        for game in games:
            row = data["picks"].get(str(game["game_id"]))
            pick = game.get("model_pick") or {}
            if row and (pick.get("version") != version or pick["home_probability"] != row["home_probability"]):
                raise RuntimeError("Website forecast differs from the first forecast")
    subprocess.run([sys.executable, check.__file__, "--save-to", str(REPORTS / ".league-data-v1")], check=True)
    print("Verified", league, version, sum(s["games"] for s in seasons), "matched replays,",
          sum(bool(g.get("model_pick")) for g in games), "current picks")


def switch(directory, action, version):
    league = directory.name
    link = directory / "active"
    current = target(link)
    if action == "status":
        print(league, current, "previous", target(directory / "previous"))
        return
    base = f"/leagues/{league}/predictions/"
    games = fetch(base + "next-slate")["games"]
    minimum = sum(s["games"] for s in fetch(base + "replays"))
    if action == "rollback":
        version = target(directory / "previous")
        data = None if version == "baseline" else read(directory, version)
        minimum = 0
    else:
        data = preflight(directory, version, current, games)
    if action == "check":
        return
    point(link, version)
    try:
        verify(league, version, minimum, data)
    except BaseException:
        point(link, current)
        print("Restored", current, file=sys.stderr)
        verify(league, current, 0, None)
        raise
    if current != version:
        point(directory / "previous", current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("league", choices=["nhl", "whl"])
    parser.add_argument("action", choices=["status", "check", "activate", "rollback"])
    parser.add_argument("version", nargs="?")
    args = parser.parse_args()
    if args.action in ("check", "activate") and not args.version:
        parser.error("Specify a candidate version")
    directory = REPORTS / "model-releases" / args.league
    # A league using the baseline may have no release directory yet.
    if args.action == "status" and not directory.exists():
        switch(directory, args.action, args.version)
        return
    with (directory / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        switch(directory, args.action, args.version)


if __name__ == "__main__":
    main()
