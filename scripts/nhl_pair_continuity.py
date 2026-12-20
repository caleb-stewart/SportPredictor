"""Compare recent on-ice pair exposure and competition within NHL teams."""
import argparse
from collections import defaultdict, deque
import os
from pathlib import Path

import numpy as np
from scipy import sparse

from scripts import nhl_evidence_audit as evidence
from scripts.nhl_forward_extension import KEYS, checked
from scripts.nhl_home_special_teams import sources
from scripts.nhl_ice_time import evaluate, summarize_predictions
from scripts.nhl_shift_impact import DIGEST, SKATERS


def aggregate(games, shots):
    if (not shots.game_id.isin(games.index).all() or shots.duplicated(["game_id", "sequence"]).any()
            or not shots.sign.isin([-1, 1]).all() or not shots.goal.isin([0, 1]).all()
            or not shots.xg.between(0, 1).all()):
        raise ValueError("Unmatched event")
    raw = shots[SKATERS].to_numpy()
    if not np.isfinite(raw).all() or (np.diff(np.sort(raw, axis=1), axis=1) <= 0).any():
        raise ValueError("Duplicate or missing skater")
    players, ids = np.unique(raw, return_inverse=True)
    ids = ids.reshape(-1, 5).astype(np.int32)
    if (np.diff(ids, axis=1) <= 0).any():
        raise ValueError("Need ordered IDs for canonical pairs")
    a, b = np.triu_indices(5, k=1)
    keys = ids[:, a]*len(players) + ids[:, b]
    pairs, idx = np.unique(keys, return_inverse=True)
    pos = games.index.get_indexer(shots.game_id)
    size = len(games)*2
    row = np.column_stack([2*pos, 2*pos+1]).ravel()
    y = shots.sign.to_numpy()[:, None]*np.column_stack([np.ones(len(pos)), shots.xg, shots.goal])
    count = np.bincount(pos)
    adjusted = []
    for v in y.T:
        mean = np.bincount(pos, v)[pos]/count[pos]
        adjusted.append(np.column_stack([v-mean, mean-v]).ravel())

    def matrix(value):
        return sparse.csr_matrix((value.repeat(10), (row.repeat(10), idx.ravel())), shape=(size, len(pairs)))

    exposure = matrix(np.ones(len(row)))
    outcomes = [matrix(v) for v in adjusted]
    if any(not np.array_equal(exposure.indices, m.indices) or not np.array_equal(exposure.indptr, m.indptr)
           for m in outcomes):
        raise ValueError("Mismatched pair summaries")
    stats = np.column_stack([m.data for m in outcomes])
    return exposure, stats


def project(history, usage, totals):
    rows = list(history)
    recent = np.asarray(usage[rows[-3:]].mean(axis=0)).ravel()
    previous = np.asarray(usage[rows[:-3]].mean(axis=0)).ravel()
    ix = (recent+previous) > 0
    p, q = recent[ix], previous[ix]
    counts = totals[ix, 0]
    skill = totals[ix, 1:]/(150+counts[:, None])
    continuity = [np.minimum(p, q).sum(), p@p, p@np.log1p(counts), p@(counts < 25)]
    return np.r_[continuity, p@skill, (p-q)@skill]


def design(games, shots):
    if games.index.has_duplicates or not games.game_date.is_monotonic_increasing:
        raise ValueError("Need unique chronological games")
    freq, values = aggregate(games, shots)
    size = np.asarray(freq.sum(axis=1)).ravel()
    usage = freq.multiply((1/np.maximum(size, 1))[:, None]).tocsr()
    teams = games[["home_team_id", "away_team_id"]].to_numpy()
    ready = np.zeros(len(games), bool)
    x = np.zeros((len(games), 10))
    totals = np.zeros((freq.shape[1], 4))
    history = defaultdict(lambda: deque(maxlen=13))
    year, last = None, None
    for day, ix in games.groupby("game_date", sort=False).indices.items():
        if np.unique(teams[ix]).size != 2*len(ix):
            raise ValueError("Repeated team on date")
        if year != games.year.iloc[ix[0]]:
            history.clear()
            year = games.year.iloc[ix[0]]
        if last is not None:
            totals *= .5**((day-last).days/180)
        last = day
        for i in ix:
            h, a = (history[t] for t in teams[i])
            if min(len(h), len(a)) >= 5:
                x[i] = project(h, usage, totals)-project(a, usage, totals)
                ready[i] = True
        for i in ix:
            for side, team in enumerate(teams[i]):
                row = i*2+side
                if size[row]:
                    area = slice(freq.indptr[row], freq.indptr[row+1])
                    ids = freq.indices[area]
                    totals[ids, 0] += freq.data[area]
                    totals[ids, 1:] += values[area]
                    history[team].append(row)
    return dict(continuity=x[:, :4], performance=x[:, 4:7], changes=x[:, 7:], combined=x), ready, len(totals)


def run(root, dest):
    import pandas as pd
    games = sources(root)
    shots = pd.read_parquet(checked(root/"research/shift-match-01/matched.parquet", DIGEST))
    inputs, ready, pairs = design(games, shots)
    expanded = evidence.forecast(evidence.load(root))
    pd.testing.assert_frame_equal(games[KEYS], expanded[KEYS], check_dtype=False, check_exact=False)
    for name, baseline in [("live", games.likelihood), ("expanded", expanded.half)]:
        out = evaluate(games[KEYS].assign(likelihood=baseline), inputs, ready)
        audit = dict(source=DIGEST, pairs=pairs, baseline=name)
        summarize_predictions(out, list(inputs), ready, audit, dest/name)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
