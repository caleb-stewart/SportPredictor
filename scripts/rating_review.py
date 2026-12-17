"""Aggregate full-season hockey replays and simulate selection using only earlier forecasts."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.compare_hockey_history import paired_interval
from scripts.forecast_audit import KEYS, join, simultaneous
from scripts.offseason_replay import verify
from scripts.rating_lab import PERIODS, choose, save

FILES = {
    "ratings": "ratings-01",
    "context": "situations-01",
    "estimators": "estimates-01",
    "targets": "targets-02",
    "memory": "steps-01",
}


def combine(root, league, manifest):
    model = root / "models/20261214" / league
    ref = pd.concat(
        [
            pd.read_csv(model / f"{split}.csv", index_col="game_id", parse_dates=["game_date"])
            for split in ("development", "evaluation")
        ]
    )
    baseline = "blend" if league == "nhl" else "combined"
    data = ref[KEYS + [baseline]].rename(columns={baseline: "v4"})
    families = {}
    for tag, folder in FILES.items():
        if tag == "context" and league != "nhl":
            continue
        path = root / "research" / folder / f"{league}.csv.gz"
        manifest[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        frame = pd.read_csv(path, index_col="game_id", parse_dates=["game_date"])
        labels = [k for k in frame if k not in KEYS + ["v4"]]
        data = join(data, frame, labels)
        families[tag] = labels
    return data, families


def metrics(frame, labels):
    if frame.empty:
        raise ValueError("Missing sample")
    y = frame.home_win.to_numpy()[:, None]
    p = frame[labels].to_numpy()
    if not (np.isin(y, [0, 1]).all() and ((p > 0) & (p < 1)).all()):
        raise ValueError("Unexpected score or probability")
    right = (p >= 0.5) == y
    original = (frame.v4.ge(0.5) == frame.home_win).to_numpy()[:, None]
    counts = right.sum(axis=0)
    gain = (right & ~original).sum(axis=0)
    lost = (~right & original).sum(axis=0)
    ll = -np.where(y, np.log(p), np.log1p(-p)).mean(axis=0)
    brier = ((y - p) ** 2).mean(axis=0)
    return {
        k: {
            "correct": int(counts[i]),
            "games": len(frame),
            "accuracy": float(counts[i] / len(frame)),
            "log_loss": float(ll[i]),
            "brier": float(brier[i]),
            "gained": int(gain[i]),
            "lost": int(lost[i]),
        }
        for i, k in enumerate(labels)
    }


def checkpoints(frame, labels):
    """Describe changed winners on all games and consecutive complete 100-game blocks."""
    if len(frame) < 100 or not frame.game_date.is_monotonic_increasing or not frame.index.is_unique:
        raise ValueError("Need at least 100 unique games in date order")
    truth = frame.home_win.to_numpy()[:, None]
    hits = (frame[labels].to_numpy() >= 0.5) == truth
    base = frame.v4.to_numpy()[:, None]
    diff = hits.astype(int) - ((base >= 0.5) == truth)
    close = (base >= 0.475) & (base <= 0.525)
    blocks = diff[: len(frame) // 100 * 100].reshape(-1, 100, len(labels))
    net = blocks.sum(axis=1)
    median = np.median(np.abs(blocks).sum(axis=1), axis=0)
    return {
        name: {
            "near": int(((diff[:, i] != 0) & close[:, 0]).sum()),
            "median": float(median[i]),
            "ahead": int((net[:, i] > 0).sum()),
            "tied": int((net[:, i] == 0).sum()),
            "behind": int((net[:, i] < 0).sum()),
        }
        for i, name in enumerate(labels)
    }


def walk(data, labels):
    pieces = []
    chosen = {}
    for year in range(2022, 2027):
        train = data[data.year < year]
        test = data[data.year == year]
        if train.empty or test.empty or train.game_date.max() >= test.game_date.min():
            raise ValueError("Invalid selection cutoff")
        name = choose(metrics(train, labels))
        chosen[str(year)] = name
        part = test[KEYS + ["v4"]].copy()
        part["walk"] = test[name]
        pieces.append(part)
    out = pd.concat(pieces)
    return {
        "choices": chosen,
        "scores": metrics(out, ["v4", "walk"]),
        "interval": paired_interval(out, "v4", "walk"),
    }


def study(data, families):
    labels = ["v4", *[n for group in families.values() for n in group]]
    if len(labels) != len(set(labels)):
        raise ValueError("Repeated name")
    result = {
        "families": families,
        "walk": walk(data, labels),
        "years": {str(y): metrics(s, labels) for y, s in data.groupby("year")},
    }
    for key, (a, b) in {**PERIODS, "all": (2015, 2026), "later": (2022, 2026)}.items():
        part = data[data.year.between(a, b)]
        scores = metrics(part, labels)
        result[key] = {
            "scores": scores,
            "intervals": simultaneous(part, "v4", labels[1:]),
            "checkpoints": checkpoints(part, labels),
        }
        if key == "screen":
            result["chosen"] = choose(scores)
            result["by_family"] = {
                family: choose({k: scores[k] for k in ["v4", *group]}) for family, group in families.items()
            }
    result["distinct"] = len({data[k].round(10).to_numpy().tobytes() for k in labels}) - 1
    result["consistent"] = [
        name
        for name in labels
        if name != "v4"
        and all(choose({k: result[key]["scores"][k] for k in ["v4", name]}) == name for key in PERIODS)
    ]
    return result


def run(root, dest):
    manifest = verify(root)
    dest.mkdir(parents=True, exist_ok=False)
    report = {}
    for league in ("nhl", "whl"):
        data, families = combine(root, league, manifest)
        result = study(data, families)
        report[league] = result
        print(
            league,
            result["distinct"],
            result["by_family"],
            result["chosen"],
            result["consistent"],
            result["walk"]["choices"],
            flush=True,
        )
        result["credit"] = "NHL and MoneyPuck.com" if league == "nhl" else "WHL, HockeyTech"
    save(dest, manifest, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest)
