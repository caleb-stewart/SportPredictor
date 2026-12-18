"""Produce an offline report with aggregate hockey statistics only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.offseason_replay import verify
from scripts.pregame_audit import rebuild_inputs, snapshot
from services.pregame_models import LEVELS, confidence


def uncertainty(frame, label):
    """Resample weeks jointly for kept and skipped games, including weeks with no selections."""
    p = frame[label].to_numpy()
    correct = (p >= 0.5) == frame.home_win.to_numpy()
    q = np.maximum(p, 1 - p)
    weeks = pd.to_datetime(frame.game_date).dt.to_period("W")
    w = weeks.nunique()
    if w < 8:
        return [None] * len(LEVELS)
    draws = np.random.default_rng(42).multinomial(w, np.full(w, 1 / w), size=5000)
    out = []
    for cut in LEVELS:
        keep = q >= cut
        values = np.column_stack([keep, ~keep, keep & correct, ~keep & correct, keep * q])
        blocks = pd.DataFrame(values, index=frame.index).groupby(weeks).sum().to_numpy()
        if min(np.count_nonzero(blocks[:, 0]), np.count_nonzero(blocks[:, 1])) < 8:
            out.append(None)
            continue
        samples = draws @ blocks
        n, m, h, g, total = samples[(samples[:, 0] > 0) & (samples[:, 1] > 0)].T
        if len(n) < 4900:
            out.append(None)
            continue
        a, b = correct[keep].mean(), correct[~keep].mean()
        out.append(
            {
                "weeks": w,
                "difference": float(a - b),
                "gap": float(a - q[keep].mean()),
                "difference_range": np.quantile(h / n - g / m, [0.025, 0.975]).tolist(),
                "gap_range": np.quantile((h - total) / n, [0.025, 0.975]).tolist(),
            }
        )
    return out


def dashboard(root, study, dest, *, live=False):
    verify(root)
    result = {"live": snapshot(root) if live else None}
    for league, name in [("nhl", "blend"), ("whl", "combined")]:
        info = json.loads((study / "report.json").read_bytes())[league]
        model = root / "models/20261214" / league
        history = pd.concat(
            [
                pd.read_csv(
                    model / f"{key}.csv",
                    index_col="game_id",
                    usecols=["game_id", "game_date", "home_win", "year", name],
                )
                for key in ("development", "evaluation")
            ]
        ).rename(columns={name: "v4"})
        scores = pd.read_csv(study / f"{league}.csv.gz", index_col="game_id")
        pd.testing.assert_frame_equal(history[history.year >= 2025], scores[history.columns])
        for period, df in [("recent", scores), *scores.groupby("year")]:
            sample = info["recent"] if period == "recent" else info["years"][str(period)]
            for k, v in sample["confidence"].items():
                v["uncertainty"] = uncertainty(df, k)
                reference = confidence(df, k)["all"]
                assert reference["correct"] == v["all"]["correct"] == sample["scores"][k]["correct"]
                np.testing.assert_allclose(reference["predicted"], v["all"]["predicted"], atol=1e-10)
        result[league] = {
            "overall": confidence(history, "v4") | {"uncertainty": uncertainty(history, "v4")},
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
    parser.add_argument(
        "--verify-inputs",
        action="store_true",
        help="Rebuild player inputs from trusted private bundles and timestamped boxes",
    )
    args = parser.parse_args()
    if args.verify_inputs:
        print("Reconstructed forecasts", rebuild_inputs(args.root))
    dashboard(args.root, args.study, args.dest, live=args.live)
