"""Compare past-only updates with archived season fits. No live writes."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.forecast_audit import simultaneous
from scripts.offseason_replay import verify
from scripts.train_hockey_v4 import scores
from services.online_hockey import METHODS, chronological


def load(root, code, hashes):
    folder = root / "models/20261214" / code
    bundle = joblib.load(folder / "private.joblib")
    games = bundle["games"].set_index("game_id")
    keys = ["year", "game_date", "home_win"]
    frames = []
    for part in ("development", "evaluation"):
        table = pd.read_csv(folder / f"{part}.csv", index_col="game_id", parse_dates=["game_date"])
        data = games.loc[table.index, [*keys, "home_team_id", "away_team_id"]].copy()
        pd.testing.assert_frame_equal(data[keys], table[keys])
        data["v4"] = table[bundle["challenger"]]
        for column, name in (
            ("linked", f"strength-verified/{code}-{part}.csv.gz"),
            ("season", f"season-final/{code}/{part}.csv"),
            ("poisson", f"goals-frozen/{code}-{part}.csv.gz"),
        ):
            path = root / "research" / name
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            source = pd.read_csv(path, index_col="game_id", parse_dates=["game_date"])
            pd.testing.assert_frame_equal(source[keys], data[keys])
            np.testing.assert_allclose(source.v4, data.v4, rtol=0, atol=1e-10)
            data[column] = source[column]
        frames.append(data)
    return pd.concat(frames, verify_integrity=True)


def select(stats):
    base = stats["v4"]
    options = [k for k in METHODS if stats[k]["correct"] >= base["correct"]
               and all(stats[k][m] < base[m] for m in ("brier", "log_loss"))]
    return min(options, key=lambda k: (-stats[k]["correct"], stats[k]["log_loss"], k), default="v4")


def run(root, dest):
    hashes = verify(root)
    dest.mkdir(parents=True, exist_ok=False)
    for code in ("nhl", "whl"):
        data = load(root, code, hashes)
        data = data.join(chronological(data), validate="one_to_one")
        result = {}
        for key, start, end in (("screen", 2015, 2021), ("check", 2022, 2024), ("recent", 2025, 2026)):
            group = data[data.year.between(start, end)]
            stats = scores(group, ["v4", *METHODS])
            result[key] = dict(scores=stats, intervals=simultaneous(group, "v4", METHODS))
            if key == "screen":
                result["selected"] = select(stats)
            print(code, key, result["selected"], {k: v["correct"] for k, v in stats.items()}, flush=True)
        result["seasons"] = {str(y): scores(group, ["v4", *METHODS]) for y, group in data.groupby("year")}
        result["credit"] = "NHL and MoneyPuck.com" if code == "nhl" else "WHL and HockeyTech"
        data.to_csv(dest / f"{code}.csv.gz", compression={"method": "gzip", "mtime": 0})
        (dest / f"{code}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (dest / "inputs.json").write_text(json.dumps(hashes, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest)
