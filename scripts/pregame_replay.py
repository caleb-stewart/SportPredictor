"""Evaluate unchanged V4 and seven controlled player and close-game forecasts."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.forecast_audit import KEYS, simultaneous
from scripts.offseason_replay import verify
from scripts.rating_lab import load, save
from scripts.rating_review import metrics
from services.pregame_models import LEVELS, close, fit, plans, predict
from services.pregame_strength import projections


def archives(root, league, games, manifest):
    daily = root / "daily/20261214"
    boxes = {}
    for gid in games.game_id:
        paths = [
            p
            for key in ("players", "history", "earlier")
            if (p := daily / key / league / f"{gid}.json").exists()
        ]
        if len(paths) != 1:
            raise ValueError(f"Need one archived box for {league} {gid}")
        raw = paths[0].read_bytes()
        manifest[str(paths[0].relative_to(root))] = hashlib.sha256(raw).hexdigest()
        boxes[gid] = json.loads(raw)
    return boxes


def confidence(frame, name):
    p = frame[name].to_numpy()
    if not len(p) or not ((p > 0) & (p < 1)).all():
        raise ValueError("Invalid probability sample")
    q = np.maximum(p, 1 - p)
    hits = (p >= 0.5) == frame.home_win.to_numpy()
    ref = frame.v4.ge(0.5).eq(frame.home_win).to_numpy()

    def summary(mask):
        n = int(mask.sum())
        out = {"games": n, "coverage": n / len(q)}
        if n:
            rate, avg = float(hits[mask].mean()), float(q[mask].mean())
            out.update(
                correct=int(hits[mask].sum()),
                v4_correct=int(ref[mask].sum()),
                accuracy=rate,
                predicted=avg,
                gap=rate - avg,
                brier=float(np.mean((hits[mask] - q[mask]) ** 2)),
            )
        return out

    bins = np.searchsorted(LEVELS, q, side="right")
    return {
        "all": summary(q >= 0.5),
        "bands": [summary(bins == k) for k in range(4)],
        "selected": [summary(q >= t) for t in LEVELS],
        "skipped": [summary(q < t) for t in LEVELS],
    }


def report(frame, labels):
    portion = frame[close(frame.v4)]
    paired = frame[frame.usable & close(frame.v4)]
    out = {
        "eligible_games": int(frame.usable.sum()),
        "scores": metrics(frame, labels),
        "confidence": {k: confidence(frame, k) for k in labels},
    }
    for key, sample in [("close", portion), ("close_eligible", paired), ("eligible", frame[frame.usable])]:
        if len(sample):
            out[key] = metrics(sample, labels)
    out["intervals"] = simultaneous(frame, "v4", labels[1:])
    return out


def replay(frame, league):
    out, fits = [], {}
    for year in (2025, 2026):
        train, test = frame[frame.year < year], frame[frame.year == year]
        if train.empty or test.empty or train.game_date.max() >= test.game_date.min():
            raise ValueError("Invalid forecast boundary")
        models = fits[str(year)] = fit(train, league)
        probs = [predict(r["v4"], r, models) for r in test.to_dict("records")]
        out.append(test[KEYS + ["v4", "usable"]].join(pd.DataFrame(probs, index=test.index)))
    return pd.concat(out), fits


def secondary(root, league, data, manifest):
    """Apply the same fixed log-odds adjustments to the previous private challenger."""
    from scipy.special import expit, logit

    folder, name = ("estimates-01", "slow__svm") if league == "nhl" else ("ratings-01", "season")
    path = root / f"daily/20261214/rating-lab/{folder}/{league}.csv.gz"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest[str(path.relative_to(root))] = sha
    other = pd.read_csv(path, parse_dates=["game_date"], index_col="game_id").loc[data.index]
    if not other[KEYS].equals(data[KEYS]):
        raise ValueError("Secondary comparison game mismatch")
    np.testing.assert_allclose(other.v4, data.v4, rtol=0, atol=1e-10)
    paired = data[KEYS + ["usable"]].copy()
    paired["v4"] = other[name]
    for label in ("players", "skaters"):
        delta = logit(data[label]) - logit(data.v4)
        paired[label] = expit(logit(other[name]) + delta).where(delta != 0, other[name])
    labels = ["v4", "players", "skaters"]
    return {
        "reference": name,
        "recent": report(paired, labels),
        "years": {str(y): report(g, labels) for y, g in paired.groupby("year")},
    }


def run(root, dest):
    manifest = verify(root)
    dest.mkdir(parents=True, exist_ok=False)
    result = {}
    for league in ("nhl", "whl"):
        bundle, frame, ref = load(root, league)
        games = bundle["games"]
        games = games[games.year >= 2021]
        boxes = archives(root, league, games, manifest)
        inputs = projections(games, boxes, league)
        frame = frame.loc[games.game_id].join(ref[["v4"]]).join(inputs)
        if frame.isna().any().any() or not frame.index.is_unique:
            raise ValueError("Incomplete joined history")
        frame = frame[frame.year >= 2022]
        data, fits = replay(frame, league)
        labels = ["v4", *plans(league)]
        result[league] = {
            "secondary": secondary(root, league, data, manifest),
            "boxes": len(boxes),
            "fits": fits,
            "recent": report(data, labels),
            "years": {str(y): report(g, labels) for y, g in data.groupby("year")},
            "credit": "NHL, MoneyPuck.com, Western Hockey League and HockeyTech",
        }
        spec = {
            "league": league,
            "through": bundle["through"],
            "v4": manifest[f"models/20261214/{league}/private.joblib"],
            "models": fit(frame, league),
            "version": 1,
        }
        raw = json.dumps(spec, sort_keys=True, allow_nan=False).encode()
        (dest / f"{league}-spec.json").write_bytes(raw)
        data.to_csv(dest / f"{league}.csv.gz", compression={"method": "gzip", "mtime": 0})
        print(league, hashlib.sha256(raw).hexdigest(), len(boxes), int(data.usable.sum()), flush=True)
    save(dest, manifest, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest)
