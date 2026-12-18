"""Produce an offline report with aggregate hockey statistics only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.offseason_replay import verify
from scripts.pregame_audit import snapshot
from services.pregame_models import confidence


def dashboard(root, study, dest, *, live=False):
    verify(root)
    result = {"live": snapshot(root) if live else None}
    for league, name in [("nhl", "blend"), ("whl", "combined")]:
        info = json.loads((study / "report.json").read_bytes())[league]
        model = root / "models/20261214" / league
        history = pd.concat(
            [
                pd.read_csv(
                    model / f"{key}.csv", index_col="game_id", usecols=["game_id", "home_win", "year", name]
                )
                for key in ("development", "evaluation")
            ]
        ).rename(columns={name: "v4"})
        scores = pd.read_csv(study / f"{league}.csv.gz", index_col="game_id")
        pd.testing.assert_frame_equal(history[history.year >= 2025], scores[history.columns])
        for period, df in [("recent", scores), *scores.groupby("year")]:
            sample = info["recent"] if period == "recent" else info["years"][str(period)]
            for k, v in sample["confidence"].items():
                reference = confidence(df, k)["all"]
                assert reference["correct"] == v["all"]["correct"] == sample["scores"][k]["correct"]
                np.testing.assert_allclose(reference["predicted"], v["all"]["predicted"], atol=1e-10)
        result[league] = {
            "recent": info["recent"],
            **info["years"],
            "history": {str(y): confidence(g, "v4") for y, g in history.groupby("year")},
        }
    template = Path(__file__).with_name("templates") / "pregame.html"
    data = json.dumps(result, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest.write_text(template.read_text().replace("__DATA__", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "study", "dest"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    dashboard(args.root, args.study, args.dest, live=args.live)
