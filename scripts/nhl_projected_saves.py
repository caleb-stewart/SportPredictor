"""Use rotation probabilities with the original NHL reference goalie save rates."""
import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.nhl_consensus_replay import checked
from scripts.nhl_ice_time import report
from scripts.nhl_regulation import load
from scripts.nhl_shot_context import FILES, boxes
from scripts.nhl_shot_talent import PLAYERS, contributions
from scripts.nhl_starter_audit import OFFICIAL
from scripts.nhl_starter_projection import goalie_forecasts
from services.goalie_rotation import samples


def changes(index, choices, rates):
    # Missing or unseen goalies retain the original team rate. The difference is zero.
    delta = (rates.quality - rates.base_rate).set_axis(
        pd.MultiIndex.from_frame(rates[["game_id", "side", "pid"]]))
    if not delta.index.is_unique or not np.isfinite(delta).all():
        raise ValueError("Ambiguous or invalid past goalie rates")
    side, slot = np.nonzero(choices.probabilities)
    goalies = choices.ids[side, slot]
    keys = pd.MultiIndex.from_arrays([index.to_numpy()[side//2], np.where(side%2, "R", "H"), goalies])
    lookup = np.zeros(choices.ids.shape)
    lookup[side, slot] = delta.reindex(keys, fill_value=0)
    weighted = (lookup * choices.probabilities).sum(axis=1)
    top = lookup[np.arange(len(lookup)), choices.probabilities.argmax(axis=1)]
    values = np.column_stack([weighted, top])
    return values[::2] - values[1::2]


def run(root, dest):
    games = load(root)
    players, audit = boxes(root, games, contributions, PLAYERS)
    choices, shot, enough, _, starts, _ = goalie_forecasts(games, players)
    bundle = joblib.load(checked(root / "models/20261214/nhl/private.joblib", OFFICIAL))
    earlier = bundle["games"].set_index("game_id").loc[games.index]
    for key in ("home_team_id", "away_team_id"):
        np.testing.assert_array_equal(earlier[key], games[key])
    np.testing.assert_array_equal(pd.to_datetime(earlier.game_date), games.game_date)
    rates = samples(bundle["games"], bundle["goalies"])[["game_id", "side", "pid", "quality", "base_rate"]]
    shift = changes(games.index, choices, rates)
    inputs = dict(weighted=shift[:, :1], top=shift[:, 1:],
                  weighted_both=np.column_stack([shift[:, 0], shot[:, 0]]),
                  top_both=np.column_stack([shift[:, 1], shot[:, 1]]),
                  joint=np.hstack([shift, shot]))
    report(games, inputs, enough, dict(files=FILES, audit=audit, starters=starts), dest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
