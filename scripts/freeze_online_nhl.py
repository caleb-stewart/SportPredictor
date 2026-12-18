"""Fit the four NHL inputs once on games through the archive boundary."""

import argparse
import json
import os
from pathlib import Path

import joblib

from scripts.export_final_replays import FREEZE, TRUSTED, checked
from scripts.goal_replay import freeze, matchups
from scripts.online_hockey_replay import load
from scripts.offseason_replay import verify
from scripts.season_trial import SPEC as SEASON
from scripts.strength_trial import SPEC as LINKED
from scripts.train_hockey_v4 import candidates
from services.hockey_v4 import features
from services.online_hockey import likelihood_state


def fit(root):
    hashes = verify(root)
    historical = load(root, "nhl", hashes)
    path = root / "models/20261214/nhl/private.joblib"
    checked(path.read_bytes(), TRUSTED["nhl"])
    bundle = joblib.load(path)
    games = bundle["games"]
    if games.game_date.max().date() > FREEZE or historical.game_date.max().date() > FREEZE:
        raise ValueError("Invalid freeze boundary")
    frame = (games.set_index("game_id")[["home_goal_count", "away_goal_count"]]
             .join(features(games, "nhl", bundle["quality"], bundle["goalies"]))
             .join(matchups(games)))
    season = root / "research/season-final/nhl/candidate.json"
    strength = root / "research/strength-verified/nhl-spec.json"
    return {
        "version": "nhl-likelihood-1", "through": str(FREEZE), "model": TRUSTED["nhl"],
        "initial": likelihood_state(historical), "inputs": hashes,
        "season": json.loads(checked(season.read_bytes(), SEASON["nhl"])),
        "linked": json.loads(checked(strength.read_bytes(), LINKED))["models"]["linked"],
        "poisson": freeze(frame, candidates("nhl")["combined"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    data = fit(args.root)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False, sort_keys=True)
    print(data["initial"])
