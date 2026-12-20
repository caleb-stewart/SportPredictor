"""Reconstruct the stakes of the upcoming game from earlier NHL standings."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.forecast_audit import simultaneous
from scripts.nhl_evidence_audit import load
from scripts.nhl_forward_extension import KEYS
from scripts.nhl_home_special_teams import sources
from scripts.nhl_ice_time import evaluate
from scripts.train_hockey_v4 import scores


def divisions(year):
    if year == 2020:
        groups = ["CGY EDM MTL OTT TOR VAN WPG", "BOS BUF NJD NYI NYR PHI PIT WSH",
                  "CAR CHI CBJ DAL DET FLA NSH TBL", "ANA ARI COL LAK MIN SJS STL VGK"]
    else:
        central = "CHI COL DAL MIN NSH STL WPG"
        pacific = "ANA CGY EDM LAK SJS VAN"
        if year < 2021:
            pacific += " ARI"
        else:
            central += " ARI" if year < 2024 else " UTA"
            pacific += " SEA"
        if year >= 2017:
            pacific += " VGK"
        groups = ["BOS BUF DET FLA MTL OTT TBL TOR", "CAR CBJ NJD NYI NYR PHI PIT WSH", central, pacific]
    return [group.split() for group in groups]


def qualify(values, sizes, exceptional):
    """Columns are clubs in division order. Input includes random tie breaks."""
    qualified = np.zeros(values.shape, bool)
    lead = np.zeros(values.shape, bool)
    offset = 0
    slots = 4 if exceptional else 3
    for i, size in enumerate(sizes):
        if i % 2 == 0:
            start = offset
        region = slice(offset, offset+size)
        div = values[:, region]
        lead[:, region] = div == div.max(axis=1, keepdims=True)
        qualified[:, region] = div >= np.partition(div, -slots, axis=1)[:, [-slots]]
        offset += size
        if i % 2 and not exceptional:
            conf = slice(start, offset)
            remaining = np.where(qualified[:, conf], -np.inf, values[:, conf])
            qualified[:, conf] |= remaining >= np.partition(remaining, -2, axis=1)[:, [-2]]
    return qualified, lead


def simulate(year, gid, sides, sizes, remaining, pace, points, draws):
    rng = np.random.default_rng(gid)
    future = remaining.copy()
    future[sides] -= 1
    if (future < 0).any():
        raise ValueError("Exceeded scheduled season")
    noise = rng.normal(size=(draws, len(points)))
    other = np.clip(np.rint(pace*future + .93*np.sqrt(future)*noise), 0, 2*future)
    finish = points + other + rng.random(other.shape)
    both = np.tile(finish, (2, 1))
    both[:draws, sides[0]] += 2
    both[draws:, sides[1]] += 2
    values = []
    for status in qualify(both, sizes, year == 2020):
        results = status[:, sides].reshape(2, draws, 2).mean(axis=1)
        values.extend([results.mean(axis=0), (results[0]-results[1])*[1, -1]])
    return np.stack(values, axis=1)


def design(games, draws=512):
    if games.index.has_duplicates or not games.game_date.is_monotonic_increasing:
        raise ValueError("Need unique chronological games")
    data = np.empty((len(games), 2, 5))
    previous = None
    for ix in games.groupby("game_date", sort=False).indices.values():
        year = games.year.iloc[ix[0]]
        if previous != year:
            if previous is not None and previous >= year:
                raise ValueError("Unordered seasons")
            groups = divisions(year)
            sizes = list(map(len, groups))
            ids = {name: i for i, name in enumerate(sum(groups, []))}
            points = np.zeros(len(ids))
            played = np.zeros(len(ids), dtype=int)
            limit = {2020: 56, 2026: 84}.get(year, 82)
            previous = year
        pending, seen = [], set()
        remaining = limit-played
        pace = (points+30*1.115)/(played+30)
        for i in ix:
            game = games.iloc[i]
            pair = [ids[game.home_team], ids[game.away_team]]
            if (pair[0] == pair[1] or seen.intersection(pair) or year != game.year
                    or game.period_ending not in ("REG", "OT", "SO")):
                raise ValueError("Ambiguous NHL date")
            seen.update(pair)
            data[i, :, :4] = simulate(year, int(game.name), pair, sizes, remaining, pace, points, draws)
            data[i, :, 4] = remaining[pair]
            pending.append((pair, int(not game.home_win), int(game.period_ending != "REG")))
        for pair, winner, extra in pending:
            points[pair[winner]] += 2
            points[pair[1-winner]] += extra
            played[pair] += 1
    chance, swing, first, seed, left = data.transpose(2, 0, 1)
    late = left <= 20
    edge = (chance >= .05) & (chance <= .95)

    def diff(*values):
        return np.column_stack([x[:, 0].astype(float)-x[:, 1] for x in values])

    inputs = dict(probability=diff(chance, chance*(1-chance)), swing=diff(swing, swing*late),
                  late=diff(late*(chance < .05), late*(chance > .95), late*chance*(1-chance)),
                  division=diff(first, seed, seed*late))
    inputs["combined"] = np.hstack(list(inputs.values()))
    return inputs, .1*diff(edge & (left <= 10))[:, 0], late.any(axis=1), data


def compare(games, base, features, shift, late):
    frame = games[KEYS].copy()
    frame["likelihood"] = games[base]
    out = evaluate(frame, features, np.ones(len(games), bool))
    out["fixed"] = np.where(shift == 0, out.likelihood, expit(logit(out.likelihood)+shift))
    methods = [*features, "fixed"]
    measurements = {}
    for label, lo, hi in [("screen", 2018, 2021), ("check", 2022, 2024), ("recent", 2025, 2026),
                          ("2025", 2025, 2025), ("2026", 2026, 2026)]:
        use = out.year.between(lo, hi)
        part = out[use]
        stats = scores(part, ["likelihood", *methods])
        if label == "screen":
            ref = stats["likelihood"]
            choices = [m for m in methods if stats[m]["correct"] >= ref["correct"]
                       and all(stats[m][k] < ref[k] for k in ("log_loss", "brier"))]
            measurements["choice"] = min(choices, key=lambda k: (-stats[k]["correct"], stats[k]["log_loss"], k),
                                         default="likelihood")
        measurements[label] = dict(scores=stats, intervals=simultaneous(part, "likelihood", methods))
        if (use & late).any():
            measurements[label]["late"] = scores(out[use & late], ["likelihood", *methods])
        print(base, label, measurements["choice"], {k: v["correct"] for k, v in stats.items()})
    return out.rename(columns={"likelihood": "base"}), measurements


def run(root, dest):
    games, ref = sources(root), load(root)
    pd.testing.assert_frame_equal(games[KEYS], ref[KEYS], check_dtype=False)
    games["reference"] = ref.reference
    features, shift, late, data = design(games)
    report = {}
    dest.mkdir(parents=True, exist_ok=False)
    for base in ("likelihood", "reference"):
        out, report[base] = compare(games, base, features, shift, late)
        out.to_csv(dest/(base+".csv.gz"), compression={"method":"gzip", "mtime":0})
    np.save(dest/"estimates.npy", data, allow_pickle=False)
    (dest/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
