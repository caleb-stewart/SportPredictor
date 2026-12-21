"""Propagate player-based penalty forecasts into pregame power-play production."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import logit

from scripts import nhl_home_opportunities as pp, nhl_skater_penalties as skaters
from scripts.nhl_forward_extension import KEYS
from scripts.nhl_home_calibration import audit
from scripts.nhl_ice_time import evaluate


def matrix(attempts, volume, production, favorite, adjustment, goals_only=False):
    # Adjustment is in penalties committed. The other team gets the power play.
    chances = attempts[:, :, 0]+adjustment[:, ::-1]
    if not np.isfinite(chances).all() or (chances < -1e-12).any():
        raise ValueError("Invalid projected opportunities")
    change = volume.copy()
    if not goals_only:
        change[:, 0] += adjustment.sum(axis=1)
    edge = change[:, :1]*(production[:, 0]-production[:, 1])
    projected = chances[:, :, None]*production
    return np.column_stack([change, edge, change[:, 0]*logit(favorite), projected[:, 0]-projected[:, 1]])


def run(root, dest):
    frame, rosters, calls, boxes = skaters.load(root)
    pred, actual, rates, enough = skaters.project(frame, rosters, calls)
    attempts, volume, production, ready = pp.estimates(frame, boxes, calls)
    np.testing.assert_allclose(attempts[:, ::-1, 0], pred, rtol=0, atol=1e-12)
    short, long = rates.transpose(2, 0, 1, 3)
    layers = attempts, volume, production, frame.twelve.to_numpy()
    inputs = {"original":matrix(*layers, np.zeros_like(pred))}
    for name, values in [("short", short), ("long", long), ("difference", short-long)]:
        x = np.stack([values[:, :, 0], values[:, ::-1, 1]], axis=2)
        delta = skaters.changes(frame.year.to_numpy(), pred, actual, x, enough)
        inputs[name] = matrix(*layers, delta)
        if name == "difference":
            inputs["partial"] = matrix(*layers, delta*.5)
            inputs["goals"] = matrix(*layers, delta, goals_only=True)
    result = evaluate(frame[KEYS].assign(likelihood=frame.twelve), inputs, ready)
    np.testing.assert_allclose(result.original, frame.twelve_combined, rtol=0, atol=1e-10)
    methods = list(inputs)[1:]
    frame = frame.join(result[methods].add_prefix("twelve_combined_"), validate="one_to_one")
    report = audit(frame, ["twelve_combined"], methods)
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
