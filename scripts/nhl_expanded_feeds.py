"""Archive only new regular-season shots and events for private NHL comparisons."""
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
from urllib.request import urlopen
from urllib.error import HTTPError
from zipfile import ZipFile

import pandas as pd

from scripts import nhl_possession as events, nhl_shot_context as shots
from scripts.nhl_consensus import delay, save
from scripts.nhl_shot_talent import PLAYERS

DATASET = "jjerlee/nhl-analytics"
SHOTS = "https://peter-tanner.com/moneypuck/downloads/shots_2026.zip"
LIMIT = 140_000_000


def download(url):
    with urlopen(url, timeout=100) as response:
        data = response.read(LIMIT + 1)
    if not data or len(data) > LIMIT:
        raise ValueError("Unexpected feed length")
    return data


def extract(key, raw, ids):
    if key == "events":
        frame = pd.read_parquet(io.BytesIO(raw), columns=events.FIELDS, filters=[("season", "=", 20262027)])
    else:
        with ZipFile(io.BytesIO(raw)) as archive:
            if len(archive.infolist()) != 1 or archive.infolist()[0].file_size > LIMIT:
                raise ValueError("Unexpected shot archive")
        frame = pd.read_csv(io.BytesIO(raw), compression="zip", usecols=[*shots.FIELDS, *PLAYERS])
        if not frame.season.eq(2026).all():
            raise ValueError("Wrong shot season")
        frame.game_id += 2026000000
    frame = frame[frame.game_id.isin(ids)]
    if frame.empty:
        raise ValueError("No new completed games yet")
    return frame.reset_index(drop=True)


def refresh(folder, key, day, ids, blocked_until):
    folder.mkdir(exist_ok=True, parents=True)
    manifest = folder/(str(day)+".json")
    cooldown = folder/"state.json"
    state = json.loads(cooldown.read_bytes()) if cooldown.exists() else {}
    if (manifest.exists() or state.get("attempt") == str(day) or not ids
            or max(blocked_until, state.get("until", 0)) > time.time()):
        return
    save(cooldown, {"attempt":str(day)}, True)
    try:
        url = SHOTS
        if key == "events":
            info = json.loads(download(f"https://huggingface.co/api/datasets/{DATASET}"))
            sha = info["sha"]
            if info["id"] != DATASET or not re.fullmatch("[a-f0-9]{40}", sha):
                raise ValueError("Unexpected event dataset")
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{sha}/data/playbyplay.parquet"
            previous = sorted(folder.glob("????-??-??.json"))
            if previous and json.loads(previous[-1].read_bytes())["source"] == url:
                return
            time.sleep(1)
        raw = download(url)
        frame = extract(key, raw, ids)
        data = frame.to_parquet(index=False)
        digest = hashlib.sha256(data).hexdigest()
        target = folder/(digest+".parquet")
        if not target.exists():
            temp = target.with_suffix(".part")
            temp.write_bytes(data)
            temp.replace(target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError("Archive conflict")
        save(manifest, dict(source=url, retrieved=dt.datetime.now(dt.UTC).isoformat(),
                            raw_sha256=hashlib.sha256(raw).hexdigest(), digest=digest,
                            file=target.name, games=frame.game_id.nunique(), rows=len(frame)))
        print(key, len(frame), "rows saved")
    except (OSError, KeyError, ValueError, TypeError) as error:
        now = time.time()
        until = now + max(3600, delay(error, now))
        status = error.code if isinstance(error,HTTPError) else None
        save(cooldown, dict(attempt=str(day), until=until, error=type(error).__name__,status=status), True)
        print(key, type(error).__name__, status, "holding previous inputs until",dt.datetime.fromtimestamp(until,dt.UTC))


def run(root):
    day = dt.datetime.now(dt.UTC).date()
    if day >= dt.date(2027, 7, 1):
        return
    daily = root/"daily/20261214"
    archive = root/"research/expanded"
    state = json.loads((daily/"cooldowns.json").read_bytes())
    rows = json.loads((archive/"slates"/f"{day}.json").read_bytes())
    ids = {g["game_id"] for g in rows if "2026-12-18" < g["game_date"] < str(day)
           and g["provider_final"] and not g["provider_pending_final"] and g["verified_stats"]}
    refresh(archive/"shots", "shots", day, ids, state.get("moneypuck", 0))
    refresh(archive/"events", "events", day, ids, 0)


if __name__ == "__main__":
    os.umask(0o077)
    run(Path.home()/".local/share/sportpredictor/v4")
