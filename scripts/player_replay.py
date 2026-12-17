"""Private roster-identity diagnostics. No historical box is a confirmed pregame lineup."""

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from scripts.archive_hockey_v4 import atomic
from scripts.compare_hockey_history import clean_games, paired_interval
from scripts.train_hockey_v4 import scores
from scripts.v4_daily import encoded, preserve
from services.player_strength import SCALES, SIGNALS, reconstruct


def fit_offsets(x, prob, y):
    # Regularized logit correction anchored on the same V4 probability.
    base = logit(np.clip(prob, 1e-6, 1 - 1e-6))
    design = np.asarray(x) * SCALES

    def objective(w):
        logits = base + design @ w
        loss = (np.logaddexp(0, logits) - y * logits).sum() + 0.5 * (w @ w)
        return loss, design.T @ (expit(logits) - y) + w

    fit = minimize(objective, np.zeros(3), jac=True, method="L-BFGS-B", bounds=[(0, 3)] * 3)
    if not fit.success:
        raise ValueError("Offset fit failed")
    return fit.x * SCALES


def diagnostics(frame):
    if len(frame) < 2 or frame.home_win.nunique() != 2:
        return {"games": len(frame)}
    weights = {"skaters": [0.3, 0.03, 0], "goalies": [0, 0, 0.5], "combined": SCALES}
    cols = ["v4", *weights]
    data = frame.copy()
    for name, weight in weights.items():
        data[name] = expit(logit(data.v4) + data[SIGNALS].values @ weight)
    return {
        "games": len(data),
        "scores": scores(data, cols),
        "paired": {k: paired_interval(data, "v4", k) for k in weights}
        if data.game_date.dt.to_period("W").nunique() >= 8
        else {},
    }


def evaluate(frame):
    train = frame[frame.year < 2025]
    test = frame[frame.year >= 2025]
    result = {
        "development": diagnostics(train),
        "recent": diagnostics(test),
        "by_year": {str(k): diagnostics(rows) for k, rows in frame.groupby("year")},
    }
    if len(train) >= 400 and train.year.nunique() >= 2 and len(test) >= 100 and test.home_win.nunique() == 2:
        if train.game_date.max() >= test.game_date.min():
            raise ValueError("Invalid date boundary")
        coef = fit_offsets(train[SIGNALS], train.v4.values, train.home_win.values)
        held = test.copy()
        held["fitted"] = expit(logit(held.v4) + held[SIGNALS].values @ coef)
        result["fitted"] = {
            "train": len(train),
            "weights": dict(zip(SIGNALS, coef.tolist(), strict=True)),
            "scores": scores(held, ["v4", "fitted"]),
            "paired": paired_interval(held, "v4", "fitted"),
        }
    return result


def dataset(root, league):
    model_dir = root / "models/20261214" / league
    name = {"nhl": "blend", "whl": "combined"}[league]
    picks = pd.concat(
        [
            pd.read_csv(model_dir / f"{split}.csv", index_col="game_id", parse_dates=["game_date"])
            for split in ("development", "evaluation")
        ]
    )
    games = pd.read_csv(root / "baseline/games.csv")
    games = clean_games(
        games[(games.league_id == {"whl": 1, "nhl": 4}[league]) & (games.game_date >= "2023-07-01")]
    )
    target = picks.loc[games.game_id, ["year", "game_date", "home_win", name]].rename(columns={name: "v4"})
    if not target[["year", "game_date", "home_win"]].equals(
        games.set_index("game_id")[["year", "game_date", "home_win"]]
    ):
        raise ValueError("V4 reference set mismatch")
    return games, target


def run(root, league):
    daily = root / "daily/20261214"
    dest = daily / "player-study" / league
    games, target = dataset(root, league)
    boxes = {}
    digest = hashlib.sha256()
    for folder in ["players", "history"]:
        for path in sorted((daily / folder / league).glob("*.json")):
            gid = int(path.stem)
            if gid not in target.index:
                continue
            raw = path.read_bytes()
            row = json.loads(raw)
            if row["league"] != league or row["game_id"] != gid or gid in boxes:
                raise ValueError("Duplicate or incorrect game")
            boxes[gid] = row
            digest.update(hashlib.sha256(raw).digest())
    frame, coverage, _ = reconstruct(games, boxes)
    frame = target.join(frame, how="inner", validate="one_to_one").sort_values("game_date")
    if frame.isna().any().any():
        raise ValueError("Missing values")
    features = preserve(
        dest / "inputs",
        json.loads(frame.reset_index().to_json(orient="records", date_format="iso", double_precision=15)),
    )
    report = {
        "league": league,
        "inputs": features,
        "box_digest": digest.hexdigest(),
        "reference_games": len(target),
        "coverage": coverage,
        "method": "roster-1",
        "code": os.environ.get("V4_COMMIT"),
        "credit": "NHL and MoneyPuck.com" if league == "nhl" else "HockeyTech",
        "warning": "Retrospective lineup identities only. Do not count as pregame predictions.",
        **evaluate(frame),
    }
    key = preserve(dest / "reports", report)
    atomic(
        dest / "latest.json", encoded({**report, "digest": key, "asof": dt.datetime.now(dt.UTC).isoformat()})
    )
    print(league, coverage, len(frame), report["recent"].get("scores", {}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    for league in ("whl", "nhl"):
        run(args.root, league)
