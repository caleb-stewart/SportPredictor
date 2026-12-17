"""Compare lost and acquired offensive production on matched private V4 forecasts."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.compare_hockey_history import paired_interval
from scripts.offseason_replay import metrics, rosters, validate_games, verify
from scripts.player_replay import dataset
from services.skater_value import METHODS, replay


def probability_intervals(data):
    """Candidate minus reference, with the same calendar-week draw for each result."""

    def losses(p):
        y = data.home_win
        return pd.DataFrame(
            {
                "log_loss": -y * np.log(p) - (1 - y) * np.log1p(-p),
                "brier": (y - p) ** 2,
            }
        )

    changes = losses(data.net) - losses(data.v4)
    changes["games"] = 1
    weeks = changes.groupby(data.game_date.dt.to_period("W")).sum().to_numpy()
    samples = np.random.default_rng(42).integers(len(weeks), size=(5000, len(weeks)))
    totals = weeks[samples].sum(axis=1)
    return {
        name: np.quantile(totals[:, i] / totals[:, 2], [0.025, 0.975]).tolist()
        for i, name in enumerate(["log_loss", "brier"])
    }


def summarize(frame):
    recent = frame[frame.year >= 2025]
    eligible = recent[recent.eligible]
    early = eligible[(eligible.home_games < 20) & (eligible.away_games < 20)]

    def report(data):
        result = metrics(data.rename(columns={"v4": "reference"}), ["reference", *METHODS, "learned"])
        if "paired" in result:
            result["net_probability_intervals"] = probability_intervals(data)
            result["against_count"] = {m: paired_interval(data, "count", m) for m in METHODS[1:]}
        return result

    return {
        "evaluation": report(recent),
        "eligible": report(eligible),
        "eligible_early": report(early),
        "years": {
            str(y): {"games": len(rows), "eligible": report(rows[rows.eligible])}
            for y, rows in frame[frame.year >= 2024].groupby("year")
        },
    }


def run(root, dest, source=None):
    manifest = {"baseline": verify(root), "boxes": {}}
    if source is not None and source["baseline"] != manifest["baseline"]:
        raise ValueError("Baseline changed")
    dest.mkdir(parents=True, exist_ok=False)
    report = {}
    for league in ("whl", "nhl"):
        games, picks = dataset(root, league)
        validate_games(games)
        boxes, audit, hashes = rosters(
            root, league, games, source["boxes"][league] if source is not None else None, scoring=True
        )
        if audit["identity"]["same_day_flags"]:
            raise ValueError("Conflicting same-day player appearances")
        manifest["boxes"][league] = hashes
        frame, teams, fits = replay(games, boxes, picks)
        report[league] = {
            "audit": audit,
            "teams": teams,
            "fits": fits,
            "source": "NHL and MoneyPuck.com" if league == "nhl" else "HockeyTech",
            **summarize(frame),
        }
        frame.to_csv(dest / f"{league}.csv.gz", compression={"method": "gzip", "mtime": 0})
        print(league, audit["coverage"], "eligible", report[league]["eligible"]["games"], flush=True)
    if source is not None and manifest != source:
        raise ValueError("Input snapshot mismatch")
    for key, value in [("inputs", manifest), ("report", report)]:
        (dest / f"{key}.json").write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest, json.loads(args.inputs.read_text()) if args.inputs else None)
