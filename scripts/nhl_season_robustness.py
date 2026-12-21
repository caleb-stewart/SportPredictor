"""Fit probability mixtures that limit historical season-level Brier regret."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from scripts.nhl_forward_extension import KEYS, checked
from scripts.nhl_home_calibration import TEAMS, audit
from scripts.nhl_opportunity_delay import EXPECTED
from scripts.nhl_scoring_process import NAMES

CORE = ["twelve", "likelihood", "nine", "reference", "half", "power", "twelve_combined"]
SOURCES = {
    "home-pp": (EXPECTED, "volume advantage favorite combined"),
    "home-calibration": ("a47c47c8b3ec14925e762a029dbada950552668f6c619406dfb4c2d1184d6cd3",
                         "league slope venue season close"),
    "opponent-graph": ("714dc13296827b1a1d99535a3428d81a6bfb0a14cb342ac8b77e49c2dae78e06",
                       "rating pair common paths joint"),
    "referee-history": ("e760f4b0c82161e758dba110e3d55e74476eeb915f858157b368d00ee93a7303",
                        "shared types sides"),
    "rink-events": ("2b30c34e7f953b7cf10273afa90963507f73250da55a8f75a8013f9dcca6b030",
                    "ordinary possession shots loose corrected difference"),
    "scoring-process": ("14e002056e079aa72c4663b81dec8529e2121e4b6a3dd5bbf5c1e83ae2a1b1dd",
                        " ".join(NAMES+["contrasts"])),
    "team-depth": ("9ff2c0d3429d8ca94d563325165c2886e34b2b6ef72bd1b9087daaab5a1ffa53",
                   "breadth shot_volume both adjusted bottom all fatigue long"),
    "travel": ("3390b28e6aaf8b32af02c636c3115201d498a24597f181c387200a6c6504404e",
               "direct load trip direction joint"),
}
RULES = ["equal", "mean", "worst", "regret", "single"]


def load(root):
    frame = None
    match = KEYS[:3]+TEAMS+CORE[:-1]
    for study, (sha, names) in SOURCES.items():
        path = checked(root/"research"/(study+"-01")/"predictions.csv.gz", sha)
        x = pd.read_csv(path, index_col="game_id", parse_dates=["game_date"])
        if frame is None:
            frame = x[match+["twelve_combined"]].copy()
        pd.testing.assert_frame_equal(frame[match], x[match])
        prefix = "twelve_"
        if study == "referee-history":
            np.testing.assert_allclose(x.opportunity, frame.twelve_combined, rtol=0, atol=1e-12)
            prefix = "opportunity_"
        members = x[[prefix+k for k in names.split()]]
        if not ((members > 0) & (members < 1)).all().all():
            raise ValueError("Incomplete family")
        frame[study] = members.mean(axis=1)
    return frame


def fit(loss):
    """Use season-wise error second moments. The first column is the reference."""
    n = loss.shape[1]
    uniform = np.ones(n)/n
    individual = np.diagonal(loss, axis1=1, axis2=2)
    best = individual.min(axis=1)
    worst = (individual-best[:, None]).max(axis=0)
    single = min(range(n), key=lambda i:(worst[i], individual[:, i].mean(), i))
    weights = dict(equal=uniform, single=np.eye(n)[single])
    # Center the quadratic at the reference for numerical precision on
    # the simplex. Express losses in units of 0.0001 Brier.
    for rule in ("mean", "worst", "regret"):
        offset = best if rule == "regret" else individual[:, 0]
        mat = 10000*(loss-offset[:, None, None])
        if rule == "mean":
            mat = mat.mean(axis=0, keepdims=True)

        def slack(v):
            return v[-1]-(mat@v[:-1])@v[:-1]

        def jac(v):
            return np.column_stack([-2*(mat@v[:-1]), np.ones(len(mat))])

        initial = np.r_[uniform, ((mat@uniform)@uniform).max()]
        result = minimize(lambda v:v[-1]+np.square(v[:-1]-uniform).sum(), initial,
                          jac=lambda v:np.r_[2*(v[:-1]-uniform), 1.],
                          method="SLSQP", bounds=[(0., 1.)]*n+[(None, None)],
                          constraints=[dict(type="ineq", fun=slack, jac=jac),
                                       dict(type="eq", fun=lambda v:v[:-1].sum()-1,
                                            jac=lambda v:np.r_[np.ones(n), 0.])],
                          options=dict(ftol=1e-10, maxiter=500))
        if (not result.success or not np.isfinite(result.x).all() or slack(result.x).min() < -1e-7
                or abs(result.x[:-1].sum()-1) > 1e-8):
            raise ValueError(f"Failed {rule} fit {result.message}")
        weights[rule] = result.x[:-1]
    return weights


def predict(frame, columns):
    probs = frame[columns].to_numpy()
    if (frame.index.has_duplicates or not frame.year.is_monotonic_increasing
            or not frame.home_win.isin([0, 1]).all()
            or not ((probs > 0) & (probs < 1)).all()):
        raise ValueError("Invalid replay")
    outputs = {k:probs[:, 0].copy() for k in RULES}
    history, weights = [], {}
    for year, ix in frame.groupby("year", sort=False).indices.items():
        if len(history) >= 3:
            values = fit(np.asarray(history))
            weights[str(year)] = {name:dict(zip(columns, w.tolist(), strict=True)) for name, w in values.items()}
            for name, w in values.items():
                outputs[name][ix] = probs[ix]@w
        residuals = probs[ix]-frame.home_win.to_numpy()[ix, None]
        history.append(residuals.T@residuals/len(ix))
    return pd.DataFrame(outputs, index=frame.index), weights


def run(root, dest):
    frame = load(root)
    weights = {}
    methods = []
    for key, columns in [("core", CORE), ("extended", CORE+list(SOURCES))]:
        forecasts, weights[key] = predict(frame, columns)
        frame = frame.join(forecasts.add_prefix("twelve_"+key+"_"), validate="one_to_one")
        methods.extend(key+"_"+k for k in RULES)
    report = audit(frame, ["twelve"], methods)
    keys = ["twelve_"+k for k in methods]
    hit = frame[keys].ge(.5).eq(frame.home_win, axis=0).astype(int)
    change = hit.sub(frame.twelve.ge(.5).eq(frame.home_win).astype(int), axis=0)
    report["annual_change"] = change.groupby(frame.year).sum().to_dict()
    report["weights"] = weights
    dest.mkdir(exist_ok=False)
    frame.to_csv(dest/"predictions.csv.gz", compression={"method":"gzip", "mtime":0})
    (dest/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
