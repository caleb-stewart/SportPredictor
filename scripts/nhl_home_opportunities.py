"""Predict how the expected number of penalties moderates NHL home advantage."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

from scripts import nhl_home_calibration as calibration, nhl_home_special_teams as power
from scripts import nhl_december_replay as newer
from scripts.nhl_forward_extension import checked, read, KEYS
from scripts.nhl_ice_time import evaluate
from scripts.nhl_penalty_ratings import penalties
from services import nhl_penalty_ratings as penalty

TEAMS_FILE = "a422d4316227668bee4cd4007eb960a8395e3b1d0940697ac72cc5380cbc107a"
CALLS = "72975109721d56e362e794c6cb9b5214275249cf4987e3bfea8e7621c5fb4e8f"
METHODS = ["volume", "advantage", "favorite", "combined"]


def load(root):
    frame = calibration.load(root)
    history = power.sources(root)
    boxes = power.boxes(root, history)
    cache = root/"research/pp-opportunities.json"
    if not cache.exists():
        raw = penalties(root, history)
        with cache.open("x") as f:
            json.dump({str(g):v for g,v in raw.items()}, f, sort_keys=True)
    calls = {int(g):v for g,v in read(cache, CALLS).items()}
    _, games = newer.cohort(root)
    for game in games:
        calls[game["game_id"]] = game["counts"]
    recent = pd.DataFrame(games)
    recent["game_date"] = pd.to_datetime(recent.game_date)
    file = checked(root/"daily/20261214/situations-2026-12-20.csv.gz", TEAMS_FILE)
    quality = power.shot_quality(file, recent)
    data = pd.read_csv(file, usecols=power.COLUMNS)
    valid = power.observations(data, recent, quality)
    boxes.update(power.power_boxes(data, valid))
    if not set(boxes).issubset(frame.index) or not set(calls).issubset(frame.index):
        raise ValueError("Non-cohort history")
    return frame, boxes, calls


def estimates(frame, boxes, calls, *, after_game=None):
    if frame.index.has_duplicates or not frame.game_date.is_monotonic_increasing:
        raise ValueError("Unordered or duplicate fixtures")
    ids = frame[calibration.TEAMS].to_numpy()
    state = penalty.initial()
    totals = defaultdict(lambda: np.zeros((2, 3)))
    seen = defaultdict(int)
    attempts = np.zeros((len(frame), 2, 4))
    production = np.zeros((len(frame), 2, 2))
    ready = np.zeros(len(frame), bool)
    league = np.array([6.,3.,1.5,1.5])*100
    n = 100
    change = np.zeros((len(frame), 4))
    for ix in frame.groupby("game_date", sort=False).indices.values():
        year = int(frame.year.iloc[ix[0]])
        if state["year"] != year:
            for v in totals.values():
                v *= .5
            penalty.season(state, year)
        if np.unique(ids[ix]).size != 2*len(ix):
            raise ValueError("Two games for the same team")
        for i in ix:
            h, a = ids[i]
            for j, (offense, defense) in enumerate(((h, a), (a, h))):
                attack = penalty.team(state, offense)
                defend = penalty.team(state, defense)
                attempts[i,j] = penalty.expected(state["league"][1-j], defend, attack)
                rates = np.stack([totals[offense][0], totals[defense][1]])
                production[i,j] = ((rates[:, :2]+6.)/(30+rates[:, 2:3]/120)).mean(axis=0)
            change[i] = attempts[i].sum(axis=0)-league/n
            ready[i] = min(seen[h],seen[a]) >= 5 and penalty.features(state,h,a)[1]
        for i in ix:
            gid = frame.index[i]
            if gid in boxes:
                data = boxes[gid][:, :3]
                if data.shape != (2,3) or not np.isfinite(data).all() or (data < 0).any():
                    raise ValueError("Invalid power play summary")
                for j, team in enumerate(ids[i]):
                    totals[team] *= power.DECAY
                    totals[team] += data[[j,1-j]]
                    seen[team] += 1
            if gid in calls:
                if after_game is None:
                    penalty.advance(state, *ids[i], calls[gid])
                else:
                    # Attempts describe power plays gained. Calls are charged
                    # to the opponent, so reverse sides for the error audit.
                    after_game(state, gid, ids[i], calls[gid], attempts[i,::-1].copy())
                total, obstruction, contact = np.sum(calls[gid], axis=0)
                league += [total, obstruction, contact, total-obstruction-contact]
                n += 1
    return attempts, change, production, ready


def design(frame, boxes, calls, *, after_game=None):
    attempts, change, production, ready = estimates(frame, boxes, calls, after_game=after_game)
    projected = attempts[:, :, :1]*production
    advantage = change[:, :1]*(production[:, 0]-production[:, 1])
    return change, advantage, projected[:, 0]-projected[:, 1], ready


def run(root, dest):
    frame, boxes, calls = load(root)
    volume, advantage, projection, ready = design(frame, boxes, calls)
    for key in calibration.BASES:
        favorite = volume[:, :1]*logit(frame[key].to_numpy())[:, None]
        inputs = dict(volume=volume, advantage=advantage, favorite=favorite,
                      combined=np.column_stack([volume, advantage, favorite, projection]))
        result = evaluate(frame[KEYS].assign(likelihood=frame[key]), inputs, ready)
        frame = frame.join(result[METHODS].add_prefix(key+"_"))
    report = calibration.audit(frame, calibration.BASES, METHODS)
    report.update(boxes=len(boxes), calls=len(calls), ready=int(ready.sum()))
    dest.mkdir(exist_ok=False)
    frame.to_csv(dest/"predictions.csv.gz", compression={"method":"gzip","mtime":0})
    (dest/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
