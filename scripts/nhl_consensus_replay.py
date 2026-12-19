"""Compare frozen V4.1 against strictly pregame market blends on all games."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from scripts.forecast_audit import simultaneous
from scripts.release_nhl import ARCHIVE
from scripts.train_hockey_v4 import scores
from services.pregame_consensus import MARKET, PARTNERS, combine, quote

REV = "857539bfbc35d8c715f20e24faf079d11d292e54"
HASHES = {"games": "ab1c10ca66eda256766f0314dbb0f44da29fd3397b3bf358dedd5f9e919cb375",
          "odds": "a7367cc45660344024aa8bbda79c6bcc0f11c34b2feb64759768068007aea59d"}
WEIGHTS = {"likelihood": 0, "quarter": .25, "half": .5, "three_quarters": .75, "market": 1.}


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Archive changed for {path.name}")
    return path


def accepted(frame, games, odds):
    lines = odds[odds.odds_description == MARKET].copy()
    lines = lines[~lines.duplicated(["game_id", "country"], keep=False)]
    games = games.set_index("game_id", verify_integrity=True)
    by_game = {}
    for row in lines.itertuples():
        gid = row.game_id
        if (not row.is_pregame or row.country not in PARTNERS or PARTNERS[row.country] != row.betting_partner
                or gid not in frame.index or gid not in games.index):
            continue
        game, base = games.loc[gid], frame.loc[gid]
        if ((row.home_team, row.away_team, row.start_time_utc) != (game.home_team, game.away_team, game.time_start)
                or (game.home_team_id, game.away_team_id, game.game_date)
                != (base.home_team_id, base.away_team_id, str(base.game_date.date()))
                or (pd.notna(row.game_date) and row.game_date != game.game_date)):
            continue
        try:
            p = quote(row.home_odds, row.away_odds, dt.datetime.fromisoformat(row.last_updated_utc),
                      dt.datetime.fromisoformat(game.time_start))
        except (ValueError, TypeError):
            continue
        if p is not None:
            by_game.setdefault(gid, {})[row.country] = p
    return by_game


def run(root, dest):
    folder = root / "research/pregame-prices"
    games, odds = (pd.read_parquet(checked(folder / f"{name}.parquet", HASHES[name])) for name in ("games", "odds"))
    frame = pd.read_csv(checked(root / "research/online-01/nhl.csv.gz", ARCHIVE), parse_dates=["game_date"])
    frame = frame.loc[frame.year >= 2024].set_index("game_id", verify_integrity=True)
    values = accepted(frame, games, odds)
    frame["sources"] = [len(values.get(i, {})) for i in frame.index]
    for name, weight in WEIGHTS.items():
        if weight:
            frame[name] = [combine(r.likelihood, list(values.get(r.Index, {}).values()), weight)
                           for r in frame.itertuples()]
    result = {"archive": HASHES, "revision": REV}
    for year in [2024, 2025, 2026, "recent"]:
        group = frame[frame.year == year] if year != "recent" else frame[frame.year > 2024]
        stats = scores(group, WEIGHTS)
        if year == 2024:
            result["choice"] = min(WEIGHTS, key=lambda k: (stats[k]["log_loss"], -stats[k]["correct"], WEIGHTS[k]))
        result[str(year)] = {
            "scores": stats, "sources": group.sources.value_counts().to_dict(),
            "intervals": simultaneous(group, "likelihood", list(WEIGHTS)[1:]),
        }
        print(year, len(group), result[str(year)]["sources"], result["choice"])
        for k, v in stats.items():
            print(k, v["correct"], round(v["accuracy"], 5), round(v["log_loss"], 5), round(v["brier"], 5))
    dest.mkdir(parents=True, exist_ok=False)
    frame.to_csv(dest / "predictions.csv.gz", compression={"method": "gzip", "mtime": 0})
    (dest / "metrics.json").write_text(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
