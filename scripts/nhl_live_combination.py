"""Replay deployable NHL components and export frozen weights with schedule state."""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.nhl_disagreement import fit, load
from scripts.nhl_ice_time import correction, summarize_predictions
from scripts.nhl_puck_drop import design
from scripts.nhl_regulation import load as game_archive
from services.nhl_combination import NAMES, estimate, pooled


def run(root, dest):
    frame = load(root)
    games = game_archive(root)
    keys = ["year", "game_date", "likelihood", "home_win"]
    pd.testing.assert_frame_equal(frame[keys], games[keys])
    x = logit(frame[list(NAMES)].to_numpy())
    y = frame.home_win.to_numpy()
    unanimous = (x >= 0).all(axis=1) | (x < 0).all(axis=1)
    groups, enough = design(games)
    z = groups["joint"]
    frame["pooled"] = frame.likelihood
    timing = np.zeros(len(games))
    for year in sorted(frame.year.unique()):
        prior = (frame.year < year).to_numpy()
        test = (frame.year == year).to_numpy()
        if prior.sum() < 500:
            continue
        weights = fit(x[prior], y[prior])
        frame.loc[test, "pooled"] = expit(x[test] @ weights)
        train = prior & enough
        coef = correction(z[train], np.eye(z.shape[1]), frame.likelihood.to_numpy()[train], y[train])
        timing[test & enough] = z[test & enough] @ coef
    for name, scale in (("keep", 0), ("half", .5), ("full", 1)):
        frame[name] = np.where(unanimous, expit(x[:, 0]+scale*timing), frame.pooled)
    spec = dict(weights=weights.tolist(), timing=coef.tolist(), through=str(games.game_date.max().date()),
                names=NAMES, fit_through=str(games.game_date[prior].max().date()))
    history = defaultdict(list)
    for gid, row in games.loc[test].iterrows():
        start = pd.Timestamp(row.time_start).to_pydatetime()
        h, a = int(row.home_team_id), int(row.away_team_id)
        p, _ = estimate(frame.loc[gid].to_dict(), spec, h, a, start, history)
        if (abs(p-frame.at[gid, "full"]) > 1e-12
                or abs(pooled(frame.loc[gid].to_dict(), spec)-frame.at[gid, "pooled"]) > 1e-12):
            raise ValueError(f"Live and replay mismatch at {gid}")
        for side in (h, a):
            history[side].append((start, h, row.period_ending != "REG"))
    spec["history"] = {team: [(t.isoformat(), site, extra) for t, site, extra in rows[-9:]]
                       for team, rows in history.items()}
    result = {"models": NAMES, "verified": int(test.sum()), "split_recent": int((~unanimous & (frame.year >= 2025)).sum())}
    summarize_predictions(frame, ["pooled", "keep", "half", "full"], np.ones(len(frame), bool), result, dest)
    (dest/"combination.json").write_text(json.dumps(spec, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
