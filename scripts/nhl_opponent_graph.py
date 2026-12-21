"""Separate NHL strength surprises from opponent-specific effects on prior dates."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import nhl_change_points as change, nhl_home_opportunities as pp
from scripts.nhl_forward_extension import checked, KEYS
from scripts.nhl_home_calibration import audit, TEAMS
from scripts.nhl_ice_time import evaluate
from scripts.nhl_opportunity_delay import EXPECTED
from scripts.nhl_travel_distance import BASES


def observations(root, frame):
    past = pp.power.sources(root)
    prior = pd.DataFrame(change.margins(root, past), index=past.index, columns=["margin","all","even"])
    _, recent = pp.newer.cohort(root)
    games = pd.DataFrame(recent)
    games["game_date"] = pd.to_datetime(games.game_date)
    file = checked(root/"daily/20261214/situations-2026-12-20.csv.gz", pp.TEAMS_FILE)
    quality = pp.power.shot_quality(file, games)
    scores = games.set_index("game_id")
    margin = (scores.home_goal_count-scores.away_goal_count).clip(-4,4)
    more = margin.rename("margin").to_frame().join(
        pd.DataFrame.from_dict(quality, orient="index", columns=["all","even"]))
    history = pd.concat([prior,more], verify_integrity=True)
    if (not history.index.equals(frame.index) or not history.margin.gt(0).eq(frame.home_win).all()
            or history.margin.eq(0).any()):
        raise ValueError("Mismatched game order or final")
    return change.surprises(frame, history.to_numpy())


def decompose(total, weight):
    # Last axis indexes the opposing team. Sum of incident errors is the
    # right hand side of the regularized graph Laplacian system.
    system = -weight.copy()
    idx = np.arange(weight.shape[-1])
    system[:,idx,idx] += weight.sum(axis=2)+10.
    ratings = np.linalg.solve(system, total.sum(axis=2)[...,None])[...,0]
    difference = ratings[:,:,None]-ratings[:,None,:]
    residual = (total-weight*difference)/(weight+3.)
    return difference, residual


def paths(matrix):
    # In R^3[i,j] the repeated-vertex paths are i,k,i,j and i,j,k,j.
    # Add back the intersection i,j,i,j once. R is skew-symmetric.
    square = matrix@matrix
    diag = np.diagonal(square, axis1=1, axis2=2)
    return square@matrix - matrix*(diag[:,:,None]+diag[:,None,:])-matrix**3


def design(frame, errors):
    if (frame.index.has_duplicates or not frame.game_date.is_monotonic_increasing
            or not frame.year.is_monotonic_increasing or errors.shape != (len(frame),4)
            or frame[TEAMS].isna().any().any() or not np.isfinite(errors[:,0]).all()
            or np.isinf(errors).any()):
        raise ValueError("Invalid game history")
    clubs = pd.Index(pd.unique(frame[TEAMS].to_numpy().ravel()))
    home, away = [clubs.get_indexer(frame[k]) for k in TEAMS]
    total = np.zeros((4,len(clubs),len(clubs)))
    weight = np.zeros_like(total)
    seen = np.zeros(len(clubs))
    ready = np.zeros(len(frame),bool)
    data = {k:np.zeros_like(errors, dtype=float) for k in ("rating","pair","common","paths")}
    previous = None
    for day, ix in frame.groupby("game_date",sort=False).indices.items():
        h, a = home[ix], away[ix]
        if np.unique(np.r_[h,a]).size != 2*len(ix):
            raise ValueError("Repeated team in slate")
        if previous is not None:
            decay = .5**((day-previous).days/180)
            total *= decay
            weight *= decay
        previous = day
        ready[ix] = np.minimum(seen[h],seen[a]) >= 5
        rating, residual = decompose(total,weight)
        data["rating"][ix] = rating[:,h,a].T
        data["pair"][ix] = residual[:,h,a].T
        data["paths"][ix] = paths(residual)[:,h,a].T
        shared = np.minimum(weight[:,h],weight[:,a])
        mean = np.divide(total,weight,out=np.zeros_like(total),where=weight>0)
        differences = ((mean[:,h]-mean[:,a])*shared).sum(axis=2)
        data["common"][ix] = (differences/(shared.sum(axis=2)+3)).T
        valid = np.isfinite(errors[ix]).T
        update = np.where(valid,errors[ix].T,0.)
        total[:,h,a] += update
        total[:,a,h] -= update
        weight[:,h,a] += valid
        weight[:,a,h] += valid
        seen[h] += 1
        seen[a] += 1
    data["joint"] = np.hstack(list(data.values()))
    return data, ready


def run(root, dest):
    archive = checked(root/"research/home-pp-01/predictions.csv.gz", EXPECTED)
    frame = pd.read_csv(archive,index_col="game_id",parse_dates=["game_date"])
    errors = observations(root,frame)
    inputs,ready = design(frame,errors)
    for key in BASES:
        out = evaluate(frame[KEYS].assign(likelihood=frame[key]),inputs,ready)
        frame = frame.join(out[list(inputs)].add_prefix(key+"_"),validate="one_to_one")
    report = audit(frame, BASES, list(inputs))
    report.update(eligible=int(ready.sum()), observed=np.isfinite(errors).sum(axis=0).tolist())
    dest.mkdir(exist_ok=False)
    frame.to_csv(dest/"predictions.csv.gz",compression={"method":"gzip","mtime":0})
    (dest/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("dest",type=Path)
    args = parser.parse_args()
    run(args.root,args.dest)
