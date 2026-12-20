"""Test whether venue-specific special teams change pregame NHL decisions."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.nhl_disagreement import MODELS
from scripts.nhl_forward_extension import FREEZE, KEYS, ORIGINAL, TEAMS, checked, cohort
from scripts.nhl_ice_time import evaluate, summarize_predictions
from services.hockey_v4 import shot_quality
from services.nhl_situations import COLUMNS, observations

EXTENSION = "09420a2feb41ac51b700158f20c8403990dc29b96c28210745983663660ce485"
DECAY = .5 ** (1 / 30)


def sources(root):
    frame, idx = cohort(root)
    new = pd.read_csv(checked(root / "research/extension-result-01/release.csv.gz", EXTENSION),
                      index_col="game_id", parse_dates=["game_date"])
    pd.testing.assert_frame_equal(frame.loc[idx, KEYS], new[KEYS], check_dtype=False)
    frame.loc[idx, MODELS] = new.loc[idx, MODELS]
    if frame[MODELS].isna().any().any():
        raise ValueError("Missing predictions")
    return frame


def boxes(root, frame):
    result = {}
    games = frame.reset_index().rename(columns={"home_score": "home_goal_count", "away_score": "away_goal_count"})
    early = games.game_date.le(str(FREEZE))
    for file, digest, subset in [
        ("snapshots/2026-12-14/moneypuck.csv.gz", ORIGINAL, games[early]),
        ("research/extension-01/teams.csv.gz", TEAMS, games[~early]),
    ]:
        path = checked(root / file, digest)
        valid = shot_quality(path, subset)
        data = pd.read_csv(path, usecols=COLUMNS)
        verified = observations(data, subset, valid)
        result.update(power_boxes(data, verified))
    return result


def power_boxes(data, verified):
    result = {}
    gid = list(verified)
    # Opponent's 5-on-4 production is the defending team's 4-on-5 concession.
    for side in ("HOME", "AWAY"):
        at_home = data.home_or_away.eq(side)
        pp = data[at_home & data.situation.eq("5on4") & data.gameId.isin(gid)].set_index("gameId")
        even = data[at_home & data.situation.eq("5on5") & data.gameId.isin(gid)].set_index("gameId")
        def rates(group):
            return group.loc[gid, ["xGoalsFor", "goalsFor", "iceTime"]].to_numpy(float)
        attack = np.column_stack([rates(pp), rates(even)])
        if side == "HOME":
            home = attack
        else:
            away = attack
    result.update(zip(gid, np.stack([home, away], axis=1), strict=True))
    return result


def transform(values):
    # Project two venue-specific chances from recent attack and opposing defence.
    # Each row is a per-game mean, in [expected goals, goals, seconds].
    h, a = values
    against = values[::-1, 1]
    seconds = (values[:, 0, 2] + against[:, 2]) * .5
    combined = (values[:, 0, :2] + against[:, :2]) / np.maximum(
        (values[:, 0, 2] + against[:, 2])[:, None], 1.)
    projected = combined * seconds[:, None]
    # Exposure, chance quality, and interaction between the two.
    return np.r_[seconds[0]-seconds[1], combined[0]-combined[1], projected[0]-projected[1],
                 (h[0, 0]*a[1, 0] - a[0, 0]*h[1, 0])]


def design(frame, history):
    if not frame.game_date.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("Games out of order or duplicated")
    teams = pd.Index(pd.unique(pd.concat([frame.home_team_id, frame.away_team_id])))
    ids = np.column_stack([teams.get_indexer(frame[k+"_team_id"]) for k in ("home", "away")])
    # Team, venue, for/against, strength, measure.
    totals = np.zeros((len(teams), 2, 2, 2, 3))
    weights = np.zeros((len(teams), 2))
    counts = np.zeros(len(teams))
    ready = np.zeros(len(frame), bool)
    overall = np.zeros((len(frame), 2, 2, 2, 3))
    local = np.zeros_like(overall)
    previous = None
    for ix in frame.groupby("game_date", sort=False).indices.values():
        year = frame.year.iloc[ix[0]]
        if previous is not None and previous != year:
            totals *= .5
            weights *= .5
        previous = year
        both = ids[ix]
        if np.unique(both).size != both.size:
            raise ValueError("A team cannot play twice on the same day")
        ready[ix] = np.all(counts[both] >= 5, axis=1)
        average = totals.sum(axis=1) / np.maximum(1., weights.sum(axis=1))[:, None, None, None]
        overall[ix] = average[both]
        local[ix] = (totals[both, [0, 1]] + 10*overall[ix]) / (
            10 + weights[both, [0, 1]])[..., None, None, None]
        for i in ix:
            x = history.get(frame.index[i])
            if x is None:
                continue
            if x.shape != (2, 6) or not np.isfinite(x).all() or (x < 0).any():
                raise ValueError("Invalid power play box")
            for side, team in enumerate(ids[i]):
                weights[team] *= DECAY
                totals[team] *= DECAY
                weights[team, side] += 1
                totals[team, side] += x[[side, 1-side]].reshape(2, 2, 3)
                counts[team] += 1

    def diff(values, strength):
        return (values[:, 0, :, strength] - values[:, 1, :, strength]).reshape(len(frame), -1)

    delta = local - overall
    features = dict(overall=diff(overall, 0), venue=diff(delta, 0),
                    matchup=np.stack([transform(v) for v in local[:, :, :, 0]]),
                    even=np.hstack([diff(overall, 1), diff(delta, 1)]))
    features["combined"] = np.hstack(list(features.values()))
    return features, ready


def run(root, dest):
    frame = sources(root)
    history = boxes(root, frame)
    inputs, ready = design(frame, history)
    recent = frame.year.ge(2025)
    votes = frame[MODELS].ge(.5)
    unanimous = (votes.all(axis=1) | ~votes.any(axis=1)) & recent
    base = frame.likelihood.ge(.5).eq(frame.home_win)
    out = evaluate(frame[KEYS].copy(), inputs, ready)
    report = dict(boxes=len(history), unanimous=int(unanimous.sum()),
                  shared_misses=int((unanimous & ~base).sum()), changes={})
    for name in inputs:
        hit = out[name].ge(.5).eq(out.home_win)
        report["changes"][name] = dict(fixed=int((unanimous & ~base & hit).sum()),
                                      lost=int((unanimous & base & ~hit).sum()))
    summarize_predictions(out, list(inputs), ready, report, dest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
