"""Combine individually frozen agreement and schedule estimates by pregame consensus."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.nhl_consensus_replay import checked
from scripts.nhl_ice_time import summarize_predictions
from scripts.nhl_puck_drop import DIGEST
from scripts.train_hockey_v4 import scores

CLOCK = "458b10798d5c5fe8c99765492a494f2c39bbe37cfdb805bf83ad365aeb0882aa"
SPLIT = ["pooled", "conditional", "vote"]


def combine(frame):
    if frame.index.has_duplicates or not frame.game_date.is_monotonic_increasing or frame.split.dtype != bool:
        raise ValueError("Expected a chronological one-to-one comparison")
    unanimous = dict(keep=frame.likelihood, full=frame.timing,
                     half=expit(.5*(logit(frame.likelihood)+logit(frame.timing))))
    options = []
    for key in SPLIT:
        for name, values in unanimous.items():
            label = key + "_" + name
            frame[label] = frame[key].where(frame.split, values)
            options.append(label)
    annual = {}
    frame["adaptive"] = frame.likelihood
    for year in sorted(frame.year.unique()):
        past = frame[frame.year < year]
        test = frame.year.eq(year)
        if len(past) < 500:
            continue
        if past.game_date.max() >= frame.loc[test, "game_date"].min():
            raise ValueError("Overlapping seasons")
        prior = scores(past, options)
        winner = min(options, key=lambda k: (-prior[k]["correct"], prior[k]["log_loss"], k))
        annual[int(year)] = winner
        frame.loc[test, "adaptive"] = frame.loc[test, winner]
    return [*options, "adaptive"], annual


def run(root, dest):
    archive = root / "research"
    frame = pd.read_csv(checked(archive/"disagreement-01/predictions.csv.gz", DIGEST),
                        index_col="game_id", parse_dates=["game_date"])
    clock = pd.read_csv(checked(archive/"puck-drop-01/predictions.csv.gz", CLOCK),
                        index_col="game_id", parse_dates=["game_date"])
    fields = ["year", "game_date", "home_win", "likelihood"]
    pd.testing.assert_frame_equal(frame[fields], clock[fields])
    frame["timing"] = clock.joint
    methods, choices = combine(frame)
    result = dict(choices=choices, groups={})
    for year, group in frame.groupby("year"):
        result["groups"][int(year)] = {
            "disputed": scores(group[group.split], ["likelihood", *SPLIT]),
            "unanimous": scores(group[~group.split], ["likelihood", "pooled_half", "pooled_full"])}
    summarize_predictions(frame, methods, np.ones(len(frame), bool), result, dest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
