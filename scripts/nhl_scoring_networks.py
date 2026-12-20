"""Test projected NHL scoring partnerships with lagged game-level evidence."""
import argparse
import os
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.forecast_audit import simultaneous
from scripts.nhl_disagreement import MODELS
from scripts.nhl_forward_extension import FOURTEEN, KEYS, checked
from scripts.nhl_home_special_teams import EXTENSION, sources
from scripts.nhl_ice_time import evaluate, matrices, players, summarize_predictions
from scripts.nhl_possession import DIGEST, FIELDS, audit
from scripts.train_hockey_v4 import scores

CREDITS = ["scoring_player_id", "assist1_player_id", "assist2_player_id"]
PRIOR = np.array([.15, .13, .10])


def records(root, frame):
    folder = root / "research/pregame-prices"
    path = checked(folder / "playbyplay.parquet", DIGEST)
    ids = {}
    groups, valid = matrices(frame, players(folder), player_ids=ids)
    skaters = ids["skater"].to_numpy(int)
    result = {}
    for year, games in frame.groupby("year"):
        raw = pd.read_parquet(path, columns=[*FIELDS, *CREDITS],
                              filters=[("season", "=", int(year*10000 + year+1))])
        events, skipped = audit(raw, games)
        goals = events.loc[events.event_type.eq("goal"), ["game_id", "home", *CREDITS]].fillna(0)
        credits = defaultdict(list)
        for gid, home, *people in goals.itertuples(index=False, name=None):
            credits[gid, int(not home)].append(tuple(map(int, people)))
        for gid in games.index.difference(skipped):
            i = frame.index.get_loc(gid)
            if not valid[i]:
                continue
            rows = []
            for side, matrix in enumerate(groups["skater"]):
                roster = set(skaters[matrix.indices[matrix.indptr[i]:matrix.indptr[i+1]]])
                lines = credits[gid, side]
                # Goalies can receive assists. Keep skater credits only.
                if (not 12 <= len(roster) <= 20
                        or any(line[0] not in roster or len(set(line)-{0}) != sum(p > 0 for p in line)
                               for line in lines)):
                    break
                rows.append((roster, [(s, a if a in roster else 0, b if b in roster else 0)
                                      for s, a, b in lines]))
            if len(rows) == 2:
                result[gid] = rows
        print(year, len(games), len(result), flush=True)
    return result


def decay(state, person, day):
    if person not in state:
        return np.zeros(4)
    last, values = state[person]
    return values * .5**((day-last)/180)


def update(state, day, roster, lines):
    for person in roster:
        values = decay(state, person, day)
        values[0] += 1
        state[person] = day, values
    for line in lines:
        for j, person in enumerate(line, 1):
            if person:
                state[person][1][j] += 1


def concentration(counts):
    n = counts.total()
    return sum(v*(v-1) for v in counts.values()) / max(n*(n-1), 1)


def projection(games, state, day, year):
    recent = [roster for season, roster, _ in games if season == year]
    if len(games) < 12 or len(recent) < 3:
        return None
    scorers, pairs = Counter(), Counter()
    for _, _, lines in games:
        for s, a, b in lines:
            scorers[s] += 1
            for partner in (a, b):
                if partner:
                    pairs[tuple(sorted([s, partner]))] += 1
    result = []
    for window in (3, 12):
        boxes = recent[-window:]
        share = Counter(p for roster in boxes for p in roster)
        weights = {p: n / len(boxes) for p, n in share.items()}
        scoring = np.zeros(3)
        for p, chance in weights.items():
            values = decay(state, p, day)
            scoring += chance * (values[1:] + 30*PRIOR)/(values[0] + 30)
        retained = sum(n*weights.get(p, 0) for p, n in scorers.items())
        linked = repeat = 0.
        for (p, q), n in pairs.items():
            chance = weights.get(p, 0)*weights.get(q, 0)
            linked += chance*n
            repeat += chance*max(0, n-1)
        result.append(np.r_[scoring, retained/max(1, scorers.total()),
                            linked/max(1, pairs.total()), repeat/max(1, pairs.total())])
    return np.r_[result[0], result[1], concentration(scorers), concentration(pairs)]


def design(frame, boxes):
    if frame.index.has_duplicates or not frame.game_date.is_monotonic_increasing:
        raise ValueError("Invalid game order")
    teams = defaultdict(lambda: deque(maxlen=36))
    state = {}
    values = np.zeros((len(frame), 14))
    ready = np.zeros(len(frame), bool)
    for date, ix in frame.groupby("game_date", sort=False).indices.items():
        day = date.toordinal()
        pending, seen = [], set()
        for i in ix:
            g = frame.iloc[i]
            ids = g.home_team_id, g.away_team_id
            if seen.intersection(ids) or ids[0] == ids[1]:
                raise ValueError("Ambiguous scheduling")
            seen.update(ids)
            h, a = [projection(teams[t], state, day, g.year) for t in ids]
            if h is not None and a is not None:
                values[i], ready[i] = h-a, True
            if g.name in boxes:
                for t, (roster, lines) in zip(ids, boxes[g.name], strict=True):
                    pending.append((t, g.year, roster, lines))
        active = set()
        for t, year, roster, lines in pending:
            if active.intersection(roster):
                raise ValueError("Player credited twice on one date")
            active.update(roster)
            teams[t].append((year, roster, lines))
            update(state, day, roster, lines)
    features = dict(production=values[:, [0, 1, 2, 6, 7, 8]], retained=values[:, [3, 4, 5, 9, 10, 11]],
                    change=values[:, :6]-values[:, 6:12], concentration=values[:, 12:], combined=values)
    return features, ready


def run(root, dest):
    frame = sources(root)
    history = records(root, frame)
    inputs, ready = design(frame, history)
    out = evaluate(frame[KEYS].copy(), inputs, ready)
    archive = root / "research"
    baseline = pd.concat([pd.read_csv(checked(archive / name, digest), index_col="game_id",
                                      usecols=["game_id", "pooled_full"]).pooled_full
                          for name, digest in (("split-01/predictions.csv.gz", FOURTEEN),
                                               ("extension-result-01/release.csv.gz", EXTENSION))],
                         verify_integrity=True)
    pd.testing.assert_index_equal(frame.index, baseline.index)
    out["reference"] = baseline
    votes = frame[MODELS].ge(.5)
    unanimous = (votes.all(axis=1) | ~votes.any(axis=1)) & frame.year.ge(2025)
    base = out.likelihood.ge(.5).eq(out.home_win)
    result = dict(boxes=len(history), changes={}, incremental={})
    for key in inputs:
        correct = out[key].ge(.5).eq(out.home_win)
        result["changes"][key] = dict(fixed=int((unanimous & ~base & correct).sum()),
                                      lost=int((unanimous & base & ~correct).sum()))
        out["plus_" + key] = expit(logit(baseline) + (logit(out[key]) - logit(out.likelihood)))
    extra = ["plus_" + k for k in inputs]
    for name, group in [("check", out[out.year.between(2022, 2024)]), ("recent", out[out.year >= 2025])]:
        result["incremental"][name] = dict(scores=scores(group, ["reference", *extra]),
                                           intervals=simultaneous(group, "reference", extra))
    summarize_predictions(out, list(inputs), ready, result, dest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
