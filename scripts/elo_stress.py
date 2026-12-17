"""Check sensitivity of logistic and support-vector picks to Elo memory and update size."""

import argparse
import os
from pathlib import Path

import numpy as np

from scripts.offseason_replay import verify
from scripts.rating_lab import analyze, fit_predict, load, replay, save, variants
from scripts.single_estimators import fit_predict as alternative_fit
from services.elo_paths import paths

GRID = {f"k{k}_r{r}": (k, r / 100) for r in (0, 25, 50, 75, 90) for k in (4, 7, 10, 14, 20, 28, 40)}


def fit(name, train, test, cols):
    return (alternative_fit if name.endswith("__svm") else fit_predict)(name, train, test, cols)


def run(root, dest):
    manifest = verify(root)
    dest.mkdir(parents=True, exist_ok=False)
    report = {}
    for league in ("nhl", "whl"):
        bundle, frame, ref = load(root, league)
        frame = frame.join(paths(bundle["games"], GRID))
        np.testing.assert_allclose(frame.elo, frame.k20_r50, atol=1e-10, rtol=0)
        plans = {
            f"{key}__{estimator}": [key, *variants(league)["no_elo"]]
            for key in GRID
            for estimator in ("logistic", "svm")
        }
        data = replay(frame, ref, plans, fit)
        np.testing.assert_allclose(data.k20_r50__logistic, ref.combined, rtol=0, atol=1e-10)
        report[league] = analyze(data)
        report[league]["credit"] = "NHL and MoneyPuck.com" if league == "nhl" else "WHL, HockeyTech"
        data.to_csv(dest / f"{league}.csv.gz", compression={"method": "gzip", "mtime": 0})
        print(league, len(data), report[league]["choice"], flush=True)
    save(dest, manifest, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest)
