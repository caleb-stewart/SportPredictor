"""Describe hockey win-rate persistence and confidence without changing any forecasts."""

import argparse
import hashlib
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.forecast_audit import KEYS
from scripts.offseason_replay import validate_games, verify
from scripts.rating_lab import PERIODS, save


def performance(games):
    """Within each season, compare every club's opening 30 with its next 30."""
    if games.game_id.duplicated().any() or not games.game_date.is_monotonic_increasing:
        raise ValueError("Expected ordered distinct games")
    clubs = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": games.game_date,
                    "team": games[side + "_team_id"],
                    "season": games.year,
                    "hit": games.home_win if side == "home" else 1 - games.home_win,
                }
            )
            for side in ("home", "away")
        ]
    ).sort_values("date")
    if clubs.duplicated(["date", "team"]).any():
        raise ValueError("Ambiguous order")
    groups = clubs.groupby(["season", "team"])
    clubs["order"] = groups.cumcount()
    used = clubs[groups.hit.transform("size").ge(60) & clubs.order.lt(60)]
    if used.empty:
        return None
    paired = used.groupby(["season", "team", used.order // 30]).hit.mean().unstack()
    return {
        "team_seasons": len(paired),
        "seasons": len(paired.index.get_level_values("season").unique()),
        "spread": float(paired[0].std()),
        "correlation": float(paired[0].corr(paired[1])),
    }


def buckets(frame, column):
    p = frame[column].to_numpy()
    y = frame.home_win.to_numpy()
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid probability")
    confidence = np.maximum(p, 1 - p)
    ix = np.searchsorted([0.55, 0.60, 0.65, 0.70], confidence, side="right")
    groups = []
    for i in range(5):
        mask = ix == i
        n = int(mask.sum())
        right = int(((p[mask] >= 0.5) == y[mask]).sum())
        groups.append(
            {
                "games": n,
                "share": n / len(frame),
                "correct": right,
                "accuracy": right / n if n else None,
                "expected": float(confidence[mask].mean()) if n else None,
            }
        )
    return groups


def decompose(nhl, whl):
    if not all(r["games"] for r in nhl + whl):
        return None
    mix = within = 0.0
    for a, b in zip(nhl, whl, strict=True):
        mix += (b["share"] - a["share"]) * (a["accuracy"] + b["accuracy"]) / 2
        within += (b["accuracy"] - a["accuracy"]) * (a["share"] + b["share"]) / 2
    return {"mix": mix, "within": within, "total": mix + within}


def run(root, dest):
    manifest = verify(root)
    out = {}
    for league in ("nhl", "whl"):
        games = joblib.load(root / "models/20261214" / league / "private.joblib")["games"]
        validate_games(games)
        path = root / "research/ratings-01" / f"{league}.csv.gz"
        manifest[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        data = pd.read_csv(path, index_col="game_id", parse_dates=["game_date"])
        reference = games[games.year >= 2015].set_index("game_id")
        if not data[KEYS].equals(reference[KEYS]):
            raise ValueError("Mismatched games")
        for period, (a, b) in {**PERIODS, "all": (2015, 2026), "later": (2022, 2026)}.items():
            sample = data[data.year.between(a, b)]
            g = games[games.year.between(a, b)]
            out.setdefault(period, {})[league] = {
                "team": performance(g),
                "one_goal": float((g.home_goal_count - g.away_goal_count).abs().eq(1).mean()),
                **{k: buckets(sample, k) for k in ("v4", "single", "elo_raw")},
            }
    for x in out.values():
        x["difference"] = {k: decompose(x["nhl"][k], x["whl"][k]) for k in ("v4", "single", "elo_raw")}
    dest.mkdir(exist_ok=False, parents=True)
    save(dest, manifest, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest)
