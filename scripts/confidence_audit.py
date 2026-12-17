"""Chronological confidence audit of frozen private hockey forecasts. No production writes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.compare_hockey_history import paired_interval


def audit(frame):
    """Fit an offset and multiplier from earlier dates in the current season.

    Penalize departures from identity. The intercept penalty approximates
    100 evenly matched games, and the slope penalty approximates 100 games
    with log odds near 0.65. Constants are fixed for both leagues.
    """
    if (
        frame.game_id.duplicated().any()
        or not frame.p.between(0, 1, inclusive="neither").all()
        or not frame.home_win.isin([0, 1]).all()
    ):
        raise ValueError("Invalid reference picks")
    result = []
    for _, season in frame.sort_values(["game_date", "game_id"]).groupby("year"):
        season = season.reset_index(drop=True).copy()
        x = np.column_stack((np.ones(len(season)), logit(season.p.to_numpy())))
        y = season.home_win.to_numpy()
        identity = np.array([0.0, 1.0])
        penalty = np.diag([25.0, 10.0])
        beta = identity.copy()
        values = np.empty((len(season), 2))
        for _, day in season.groupby("game_date", sort=False):
            i = day.index[0]
            prior = x[:i]
            for _ in range(12):
                prob = expit(prior @ beta)
                grad = prior.T @ (prob - y[:i]) + penalty @ (beta - identity)
                curvature = prior.T @ ((prob * (1 - prob))[:, None] * prior) + penalty
                step = np.linalg.solve(curvature, grad)
                beta -= step
                if np.max(np.abs(step)) < 1e-9:
                    break
            else:
                raise ValueError("Calibration did not converge")
            values[day.index] = beta
        season["adjusted"] = expit(np.sum(x * values, axis=1))
        result.append(season)
    return pd.concat(result, ignore_index=True)


def metrics(frame, key):
    p = frame[key]
    y = frame.home_win
    correct = p.ge(0.5).eq(y)
    return {
        "correct": int(correct.sum()),
        "accuracy": float(correct.mean()),
        "brier": float(((p - y) ** 2).mean()),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))),
    }


def compare(frame):
    high = frame[frame.p.sub(0.5).abs().round(12) >= 0.20]
    return {
        "games": len(frame),
        "original": metrics(frame, "p"),
        "adjusted": metrics(frame, "adjusted"),
        "paired": paired_interval(frame, "p", "adjusted"),
        "high_confidence": {
            "games": len(high),
            "wins": int(high.p.ge(0.5).eq(high.home_win).sum()),
            "mean": float((0.5 + abs(high.p - 0.5)).mean()) if len(high) else None,
            "adjusted_for_same_picks": float(np.where(high.p >= 0.5, high.adjusted, 1 - high.adjusted).mean())
            if len(high)
            else None,
        },
    }


def report(directory, league):
    model = {"whl": "combined", "nhl": "blend"}[league]
    rows = pd.concat(
        [
            pd.read_csv(
                directory / f"{label}.csv",
                parse_dates=["game_date"],
                usecols=["game_id", "year", "game_date", "home_win", model],
            )
            for label in ("development", "evaluation")
        ]
    )
    frame = audit(rows.rename(columns={model: "p"}))
    return {
        "source": "NHL and MoneyPuck.com" if league == "nhl" else "HockeyTech",
        "development": compare(frame[frame.year < 2025]),
        "evaluation": compare(frame[frame.year >= 2025]),
        "by_season": {str(k): compare(data) for k, data in frame.groupby("year")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_root", type=Path)
    args = parser.parse_args()
    print(
        json.dumps({lg: report(args.model_root / lg, lg) for lg in ("whl", "nhl")}, indent=2, allow_nan=False)
    )
