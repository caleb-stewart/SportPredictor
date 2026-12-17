"""Verify linear hockey candidates against every replay before freezing pregame weights."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.offseason_replay import verify
from scripts.rating_lab import load, variants
from scripts.rating_review import combine
from scripts.single_estimators import estimator
from services.elo_paths import POINT, SLOW_K, paths
from services.hockey_ratings import alternative
from services.schedule_strength import adjusted
from services.trainer import build_base_estimator

PRIMARY = "slow__svm"


def inputs(games, fixtures=None):
    ratings = paths(games, {"slow_win": (SLOW_K, 0.5), "k10_r50": (10, 0.5), "k10_r75": (10, 0.75)}, fixtures)
    ratings["slow_win"] *= POINT
    return ratings.join(adjusted(games, fixtures))


def candidates():
    groups = variants("nhl")
    return {
        PRIMARY: groups["replace_slow_win"],
        "k10_r50__svm": ["k10_r50", *groups["no_elo"]],
        "standard__svm": groups["single"],
        "linked__svm": groups["linked"],
        "single": groups["single"],
        "no_elo": groups["no_elo"],
        "k10_r75__logistic": ["k10_r75", *groups["no_elo"]],
    }


def coefficients(frame, columns, svm):
    clf = make_pipeline(StandardScaler(), estimator("svm")) if svm else build_base_estimator()
    fitted = clf.fit(frame[columns], frame.home_win)
    scale, model = fitted[0], fitted[1]
    w = model.coef_[0] / scale.scale_
    intercept = model.intercept_[0] - w @ scale.mean_
    factor = 2.0 if svm else 1.0
    return {
        "weights": dict(zip(columns, (factor * w).tolist(), strict=True)),
        "intercept": float(intercept * factor),
    }


def score(frame, model):
    weights = model["weights"]
    return expit(frame[list(weights)].values @ list(weights.values()) + model["intercept"])


def run(root, dest):
    manifest = verify(root)
    reference, _ = combine(root, "nhl", manifest)
    bundle, frame, _ = load(root, "nhl")
    frame = frame.join(inputs(bundle["games"]))
    # Use the same arithmetic as the estimator replay for fitting. Tiny round-off
    # differences in the Elo scale can change a solver's stopping iteration.
    train_inputs = frame.copy()
    train_inputs["slow_win"] = alternative(bundle["games"]).slow_win
    np.testing.assert_allclose(train_inputs.slow_win, frame.slow_win, rtol=0, atol=1e-12)
    models = {}
    for name, columns in candidates().items():
        svm = name.endswith("__svm")
        for year, ref in reference.groupby("year"):
            train = train_inputs[train_inputs.year < year]
            if train.game_date.max() >= ref.game_date.min():
                raise ValueError("Invalid history")
            model = coefficients(train, columns, svm)
            np.testing.assert_allclose(score(frame.loc[ref.index], model), ref[name], atol=1e-10, rtol=0)
        models[name] = coefficients(train_inputs, columns, svm)
        print(name, "verified", flush=True)
    dest.mkdir(parents=True, exist_ok=False)
    spec = {
        "models": models,
        "through": bundle["through"],
        "v4": manifest["models/20261214/nhl/private.joblib"],
        "league": "nhl",
        "primary": PRIMARY,
    }
    for key, obj in [("nhl-spec", spec), ("inputs", manifest)]:
        (dest / f"{key}.json").write_text(json.dumps(obj, sort_keys=True, allow_nan=False))
    print(len(reference), list(models), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest)
