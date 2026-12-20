"""Pregame lineup strength from monthly regularized five-on-five skater effects."""
import argparse
from collections import defaultdict, deque
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import cg

from scripts.nhl_forward_extension import KEYS, checked
from scripts.nhl_home_special_teams import sources
from scripts.nhl_ice_time import evaluate, summarize_predictions
from scripts.nhl_shift_match import SKATERS

DIGEST = "55e8f5561b3d1b05b6331274bf2d15071e75dc3e7bbe9857252379b40d24dc7b"
CHANNELS = ["attempts", "chances", "goals"]


def encode(shots, frame):
    if (not shots.game_id.isin(frame.index).all() or shots.duplicated(["game_id", "sequence"]).any()
            or not shots.sign.isin([-1, 1]).all() or not shots.goal.isin([0, 1]).all()
            or not shots.xg.between(0, 1).all() or not shots.period.isin([1, 2, 3]).all()
            or not shots.margin.between(-3, 3).all()):
        raise ValueError("Invalid shot history")
    raw = shots[SKATERS].to_numpy()
    if (not np.isfinite(raw).all() or (raw < 8000000).any() or (raw >= 9000000).any()
            or (np.diff(np.sort(raw, axis=1), axis=1) == 0).any()):
        raise ValueError("Unmatched skaters")
    players = pd.Index(np.unique(raw))
    ids = players.get_indexer(raw.ravel()).reshape(raw.shape)
    m, n = len(shots), len(players)
    locations = np.repeat(np.arange(m), 5)
    def side(values):
        return sparse.csr_matrix((np.ones(5*m), (locations, values.ravel())), shape=(m, n))
    home, away = side(ids[:, :5]), side(ids[:, 5:])
    context = np.column_stack((np.ones(m), shots.margin, shots.period.eq(2), shots.period.eq(3)))
    x = sparse.hstack([home-away, context], format="csr")
    y = shots.sign.to_numpy()[:, None] * np.column_stack((np.ones(m), shots.xg, shots.goal))
    # Average exposure per game sums to five for each team, regardless of pace.
    pos = frame.index.get_indexer(shots.game_id)
    avg = sparse.csr_matrix((1/np.bincount(pos)[pos], (pos, np.arange(m))), shape=(len(frame), m))
    return x, y, pos, [avg@home, avg@away]


def solve(gram, rhs, penalty):
    matrix = gram + sparse.diags(penalty)
    precondition = sparse.diags(1/matrix.diagonal())
    columns = []
    for y in rhs.T:
        beta, info = cg(matrix, y, M=precondition, rtol=1e-9, maxiter=500)
        if info or not np.isfinite(beta).all():
            raise ValueError("Skater fit failed")
        columns.append(beta)
    return np.column_stack(columns)


def projections(frame, shots, ridge=1000., half_life=300.):
    if not frame.game_date.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("Require unique chronological games")
    x, y, pos, exposure = encode(shots, frame)
    dates = frame.game_date.to_numpy(dtype="datetime64[D]").astype(int)
    teams = frame[["home_team_id", "away_team_id"]].to_numpy()
    penalty = np.r_[np.full(x.shape[1]-4, ridge), np.ones(4)]
    gram = sparse.csr_matrix((x.shape[1], x.shape[1]))
    rhs = np.zeros((x.shape[1], 3))
    seen = np.bincount(pos, minlength=len(frame)) > 0
    history = defaultdict(lambda: deque(maxlen=25))
    ready = np.zeros(len(frame), bool)
    projected = np.zeros((len(frame), 2, 3))
    last, season = None, None
    stop = 0
    # Freeze every fit before the month and advance through each date using
    # only exposure from prior games. Team changes do not reset player skill.
    for month, ix in frame.groupby(frame.game_date.dt.to_period("M"), sort=False).indices.items():
        start = int(month.start_time.to_datetime64().astype("datetime64[D]").astype(int))
        if last is not None:
            retention = .5**((start-last)/half_life)
            updates = np.flatnonzero((pos >= stop) & (pos < ix[0]))
            z = x[updates]
            ages = start-dates[pos[updates]]
            if (ages <= 0).any():
                raise ValueError("Monthly cutoff error")
            w = .5**(ages/half_life)
            gram = retention*gram + z.T@z.multiply(w[:, None]).tocsr()
            rhs = retention*rhs + z.T@(w[:, None]*y[updates])
        stop, last = ix[0], start
        if frame.year.iloc[ix[0]] != season:
            season = frame.year.iloc[ix[0]]
            history.clear()
        beta = solve(gram, rhs, penalty)[:-4]
        value = np.stack([side@beta for side in exposure], axis=1)
        for day in np.unique(dates[ix]):
            group = ix[dates[ix] == day]
            if np.unique(teams[group]).size != 2*len(group):
                raise ValueError("Ambiguous team date")
            for i in group:
                if min(len(history[t]) for t in teams[i]) < 5:
                    continue
                ready[i] = True
                for sign, t in zip((1, -1), teams[i], strict=True):
                    prev = np.array([value[j, side] for j, side in history[t]])
                    projected[i, 0] += sign*prev[-5:].mean(axis=0)
                    projected[i, 1] += sign*prev.mean(axis=0)
            for i in group:
                if seen[i]:
                    for side, team in enumerate(teams[i]):
                        history[team].append((i, side))
    recent = projected[:, 0]
    inputs = {k:recent[:, [j]] for j,k in enumerate(CHANNELS)}
    inputs.update(joint=recent, changes=recent-projected[:, 1])
    return inputs, ready


def run(root, dest):
    frame = sources(root)
    shots = pd.read_parquet(checked(root/"research/shift-match-01/matched.parquet", DIGEST))
    inputs, ready = projections(frame, shots)
    out = evaluate(frame[KEYS].copy(), inputs, ready)
    audit = dict(archive=DIGEST, games=shots.game_id.nunique(), attempts=len(shots))
    summarize_predictions(out, list(inputs), ready, audit, dest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
