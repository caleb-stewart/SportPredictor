"""Do the new hockey inputs add information to the existing 14-model rule?"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.forecast_audit import simultaneous
from scripts.nhl_forward_extension import KEYS, checked
from scripts.nhl_ice_time import correction
from scripts.train_hockey_v4 import scores

FILES = {
    "partnership-01": ("14deec86e617d3514c90fdd80a2f04a8b134a5bda50344159a88e5eb7f69f74b",
                       ["reference", "production", "retained"]),
    "latent-01": ("66fb7aacb400c81a27abd54249c7499830f7ad2ed9e28e29a0288382d44f9307",
                  ["quality", "standalone"]),
    "home-special-01": ("91a4cc58e48bf1ba871e2f73d2ae016c3fc8b539067e3ccea383acfb6b442e48", ["overall"]),
}
OPTIONS = ["chances", "power", "half", "all_years", "last_three"]
MODELS = ["likelihood", "reference", *OPTIONS]


def load(root):
    frame = None
    for name, (digest, columns) in FILES.items():
        part = pd.read_csv(checked(root / "research" / name / "predictions.csv.gz", digest),
                           usecols=["game_id", *KEYS, *columns], parse_dates=["game_date"])
        part = part.set_index("game_id", verify_integrity=True)
        if frame is None:
            frame = part
        else:
            pd.testing.assert_frame_equal(frame[KEYS], part[KEYS])
            frame = frame.join(part[columns], validate="one_to_one")
    return frame


def forecast(frame):
    sources = ["quality", "overall", "standalone", "production", "retained"]
    p = frame[["likelihood", "reference", *sources]]
    if (frame.index.has_duplicates or not frame.game_date.is_monotonic_increasing
            or not frame.year.is_monotonic_increasing or not ((p > 0) & (p < 1)).all().all()
            or not frame.home_win.isin([0, 1]).all()):
        raise ValueError("Expect complete chronological predictions")
    out = frame[[*KEYS, "reference"]].copy()
    base = logit(out.reference.to_numpy())
    x = logit(frame[sources].to_numpy()) - logit(out.likelihood.to_numpy())[:, None]
    out["chances"] = expit(base + x[:, 0])
    out["power"] = expit(base + x[:, 1])
    out["half"] = expit(base + .5*(x[:, 0]+x[:, 1]))
    for name, window in (("all_years", None), ("last_three", 3)):
        out[name] = out.reference
        for year in frame.year.unique():
            train = frame.year.lt(year).to_numpy()
            if window:
                train &= frame.year.ge(year-window).to_numpy()
            test = frame.year.eq(year).to_numpy()
            if train.sum() < 500:
                continue
            if frame.game_date[train].max() >= frame.game_date[test].min():
                raise ValueError("Overlapping years")
            shift = correction(x[train], x[test], out.reference.to_numpy()[train], out.home_win.to_numpy()[train])
            out.loc[test, name] = expit(base[test] + shift)
    return out


def reliability(frame, models):
    hit = frame[models].ge(.5).eq(frame.home_win, axis=0).astype(int)
    hit["games"] = 1
    blocks = hit.groupby(frame.game_date.dt.to_period("W")).sum().to_numpy()
    if len(blocks) < 8 or blocks[:, -1].sum() != len(frame):
        raise ValueError("Need complete weekly blocks")
    rng = np.random.default_rng(42)
    sample = rng.multinomial(len(blocks), np.full(len(blocks), 1/len(blocks)), size=10000) @ blocks
    observed = hit[models].mean().to_numpy()
    error = sample[:, :-1]/sample[:, [-1]] - observed
    radius = float(np.quantile(np.abs(error).max(axis=1), .95))
    target = (62*len(frame) + 99)//100
    return {key: dict(weeks=len(blocks), correct=int(hit[key].sum()), games=len(frame),
                      accuracy=float(p), low=max(0., float(p)-radius), high=min(1., float(p)+radius),
                      shortfall=max(0, target-int(hit[key].sum()))) for key, p in zip(models, observed, strict=True)}


def run(root, dest):
    out = forecast(load(root))
    report = {"inputs": FILES}
    for key, a, b in [("screen", 2018, 2021), ("check", 2022, 2024), ("recent", 2025, 2026),
                      ("2025", 2025, 2025), ("2026", 2026, 2026)]:
        group = out[out.year.between(a, b)]
        stats = scores(group, MODELS)
        if key == "screen":
            ref = stats["reference"]
            eligible = [m for m in OPTIONS if stats[m]["correct"] >= ref["correct"]
                        and all(stats[m][k] < ref[k] for k in ("brier", "log_loss"))]
            report["choice"] = min(eligible, key=lambda m: (-stats[m]["correct"], stats[m]["log_loss"], m),
                                   default="reference")
        report[key] = dict(scores=stats, reliability=reliability(group, MODELS),
                           differences=simultaneous(group, "reference", OPTIONS))
        print(key, report["choice"], {k: v["correct"] for k, v in stats.items()})
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    out.to_csv(dest / "predictions.csv.gz", compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
