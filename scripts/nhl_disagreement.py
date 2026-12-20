"""Compare out-of-season NHL forecasts and quantify the limits of choosing among them."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from scripts.nhl_consensus_replay import checked
from scripts.nhl_ice_time import summarize_predictions

SOURCES = {
    "online-01/nhl.csv.gz": ["likelihood", "v4", "poisson", "linked", "season"],
    "steps-01/nhl.csv.gz": ["k10_r50__svm"],
    "estimates-01/nhl.csv.gz": ["linked__svm"],
    "ratings-01/nhl.csv.gz": ["replace_slow_win"],
    "situations-01/nhl.csv.gz": ["slow_credit"],
    "nhl-regulation-01/predictions.csv.gz": ["single"],
    "shot-context-01/predictions.csv.gz": ["style"],
    "starter-01/predictions.csv.gz": ["weighted"],
    "nhl-possession-01/predictions.csv.gz": ["discipline"],
    "penalty-ratings-01/predictions.csv.gz": ["joint"],
}
MODELS = sum(SOURCES.values(), [])
FITS = ["pooled", "conditional", "winner"]
METHODS = ["average", "vote", *FITS]
HASHES = {
    "online-01/nhl.csv.gz": "d15822e3b9a03d5b53e7e2cca237a6804d8626b06910c64c5573ae73221a4f4b",
    "steps-01/nhl.csv.gz": "a3a1cd342ad86fb3d1d6ca2f570a520dd0c8df5bd4e1f8ce6796f78008a853f3",
    "estimates-01/nhl.csv.gz": "89a7cb9ac05a75c0bdee280c0b53b9aad16099f23b5218861fe0b6647223ca6f",
    "ratings-01/nhl.csv.gz": "248266e0f4a68b0530219331d1aacbfc4d0b35c3812241d5810abdab50486620",
    "situations-01/nhl.csv.gz": "95385eb592fd4709a447a668a4822cc9e900c245e9a5716c7fc7c2551b721751",
    "nhl-regulation-01/predictions.csv.gz": "03821b353a3998f4f6013db52efd026ae189e5ca2340c663b4d82f5c18c6987a",
    "shot-context-01/predictions.csv.gz": "a6c5d1275882fb7eaac2ad0ccdda70b7080ae39587e420d4b858917cdcbd483d",
    "starter-01/predictions.csv.gz": "ec6f96d23a03d7dfde5409ba79068bfa0d49523bb002f7b46cfc9aabce3162a6",
    "nhl-possession-01/predictions.csv.gz": "d0a70dd45edfbf1aced597a59918a73fd1922fc395e8693e663ce0eb8ea573e5",
    "penalty-ratings-01/predictions.csv.gz": "e7e88d505e63c028481ae68a0f39c7eeb4344eee5d99f36b5b9e5b686bc6fe45",
}


def load(root):
    keys = ["year", "game_date", "home_win"]
    frame = None
    for file, cols in SOURCES.items():
        path = checked(root/"research"/file, HASHES[file])
        part = pd.read_csv(path, usecols=["game_id", *keys, *cols], parse_dates=["game_date"])
        part = part.set_index("game_id", verify_integrity=True)
        if frame is None:
            frame = part
            continue
        reg = "single" in cols
        subset = frame[frame.year >= 2018] if reg else frame
        pd.testing.assert_frame_equal(part[keys].sort_index(), subset[keys].sort_index())
        frame = frame.join(part[cols], validate="one_to_one")
        if reg:
            frame.loc[frame.year < 2018, "single"] = frame.likelihood
    return frame


def fit(x, y, smooth=False):
    uniform = np.full(x.shape[1], 1/x.shape[1])

    def objective(w):
        score = x @ w
        if smooth:
            signed = (1-2*y.astype(float)) / .05
            err = expit(signed*score)
            loss = err.mean()
            grad = x.T @ (err*(1-err)*signed)
        else:
            loss = (np.logaddexp(0, score)-y*score).mean()
            grad = x.T @ (expit(score)-y)
        diff = w-uniform
        return loss + .005*(diff@diff), grad/len(x) + .01*diff

    result = minimize(objective, uniform, jac=True, method="SLSQP", bounds=[(0, 1)]*len(uniform),
                      constraints=dict(type="eq", fun=lambda w: w.sum()-1, jac=lambda w: np.ones_like(w)),
                      options=dict(ftol=1e-10, maxiter=300))
    if not result.success or abs(result.x.sum()-1) > 1e-8:
        raise ValueError(result.message)
    return result.x


def predict(frame):
    p = frame[MODELS].to_numpy()
    if not ((p > 0) & (p < 1)).all() or not frame.game_date.is_monotonic_increasing:
        raise ValueError("Incomplete or unordered predictions")
    votes = (p >= .5).sum(axis=1)
    split = (votes > 0) & (votes < len(MODELS))
    direction = np.where(2*votes == len(MODELS), p[:, 0] >= .5, 2*votes > len(MODELS))
    frame["average"] = p.mean(axis=1)
    frame["vote"] = .5 + np.where(direction, 1, -1)*abs(frame.average-.5)
    x = logit(p)
    years = frame.year.to_numpy()
    y = frame.home_win.to_numpy()
    weights = {}
    for method in FITS:
        pred = p[:, 0].copy()
        weights[method] = {}
        for year in sorted(set(years)):
            prior = years < year
            ix = years == year
            if prior.sum() < 500 or (prior & split).sum() < 100:
                continue
            train = prior if method == "pooled" else prior & split
            w = fit(x[train], y[train], smooth=method == "winner")
            weights[method][int(year)] = w.tolist()
            pred[ix] = expit(x[ix] @ w)
        frame[method] = pred
    frame["split"] = split
    return weights


def diagnostic(group):
    base = group.likelihood.ge(.5).eq(group.home_win)
    fixed = int((base & ~group.split).sum())
    free = int(group.split.sum())
    required = (len(group)*62 + 99)//100 - fixed
    changes = {}
    for method in METHODS:
        hit = group[method].ge(.5).eq(group.home_win)
        if ((hit != base) & ~group.split).any():
            raise ValueError("Combination changed a unanimous pick")
        changes[method] = dict(corrected=int((hit & ~base).sum()), introduced=int((~hit & base).sum()),
                               split_hits=int((hit & group.split).sum()))
    return dict(games=len(group), unanimous_hits=fixed, unanimous_errors=len(group)-free-fixed, split=free,
                needed_on_split=max(0, required), baseline_on_split=int((base & group.split).sum()), changes=changes)


def run(root, dest):
    frame = load(root)
    weights = predict(frame)
    details = {str(y): diagnostic(part) for y, part in frame.groupby("year")}
    details["recent"] = diagnostic(frame[frame.year >= 2025])
    print(details["recent"])
    result = dict(inputs=HASHES, columns=MODELS, weights=weights, disagreement=details)
    summarize_predictions(frame, METHODS, np.ones(len(frame), bool), result, dest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
