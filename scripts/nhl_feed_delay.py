"""Stress test the expanded trial when supplementary feeds are one or two days late."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

from scripts import nhl_evidence_audit as evidence, nhl_expanded_inputs as prepare
from scripts import nhl_expanded_trial as trial, nhl_forward_extension as prior
from scripts.nhl_home_special_teams import sources, EXTENSION
from scripts.train_hockey_v4 import scores
from services.nhl_situations import rate

SLATE = "6e9a3e83358e9327d3b43e1a82225736467736040caafb27574dc7043e0d56e2"
LAGS = (0, 1, 2)


def queries(target):
    # Insert read-only queries just before the day whose updates are withheld.
    # Distinct minutes keep queries isolated even when adjacent slates overlap.
    parts = []
    for lag in LAGS:
        q = target[prepare.COLS].copy()
        q["fixture_date"] = q.game_date
        q["game_date"] = q.game_date-pd.Timedelta(days=lag, minutes=lag+1)
        q["original"] = q.index
        q["lag"] = lag
        q["likelihood"] = .5
        q.index = -(q.index*10+lag)
        parts.append(q)
    return pd.concat(parts, verify_integrity=True)


def team_features(games, observed, quality, query):
    # Only supplemental features are delayed. Retain pregame rest, ratings,
    # scores, shots on goal and projected save estimates from the full replay.
    credit = defaultdict(lambda: np.zeros(11))
    xg = defaultdict(lambda: np.zeros(2))
    year = None
    fields = ["game_date", "home_team_id", "away_team_id", "year"]
    rows = pd.concat([games.set_index("game_id")[fields], query[fields]], verify_integrity=True)
    values = {}
    for r in rows.sort_values("game_date", kind="stable").itertuples():
        if year != r.year:
            for team in credit:
                credit[team] *= .4
            for team in xg:
                xg[team] *= .5
            year = r.year
        h, a = r.home_team_id, r.away_team_id
        gid = r.Index
        if gid < 0:
            delta = rate(credit[h])-rate(credit[a])
            values[gid] = [*(xg[h]-xg[a]), delta[1], delta[4]+delta[5]]
        if gid in quality:
            diff = .055*(quality[gid]-np.array([.20, .12])-(xg[h]-xg[a]))
            xg[h] += diff
            xg[a] -= diff
        if gid in observed:
            for team, line in zip((h, a), observed[gid], strict=True):
                credit[team] *= .97
                credit[team][:10] += line
                credit[team][10] += 1
    return pd.DataFrame.from_dict(values, orient="index",
                                  columns=["xg_all", "xg_even", "shot_credit", "special_net"])


def run(root, dest):
    research = root/"research"
    rows = prior.read(research/"expanded/slates/2026-12-20.json", SLATE)
    _, recent, fixtures = prepare.build_frame(root, rows, "2026-12-20")
    table = sources(root)
    target = table[table.year.eq(2026)]
    query = queries(target)
    x, boxes, games, observed, quality = prepare.rating_data(root, recent, fixtures, {})
    delayed = team_features(games, observed, quality, query)
    q = x.loc[query.original].set_axis(query.index)
    q[delayed.columns] = delayed
    q["home_win"] = np.nan
    rates = prepare.fit_ratings(pd.concat([x[x.year < 2026], q]))
    zero = query[query.lag.eq(0)]
    np.testing.assert_allclose(rates.loc[zero.index], target[prepare.RATINGS], rtol=0, atol=1e-10)
    offsets, _ = prepare.shifts(root, table, boxes, {}, queries=query)
    audit = evidence.load(root)
    actual = evidence.forecast(audit).loc[target.index]
    pinned = target.join(audit[["quality", "overall"]])
    expected = logit(pinned[prepare.OFFSETS].to_numpy())-logit(target.likelihood.to_numpy())[:, None]
    np.testing.assert_allclose(logit(offsets.loc[zero.index].to_numpy()), expected, rtol=0, atol=1e-10)
    mix = prior.read(research/"disagreement-01/metrics.json", trial.WEIGHTS)
    nine = pd.concat([pd.read_csv(prior.checked(research/path, digest), index_col="game_id")["full"]
                      for path, digest in [("live-combination-01/predictions.csv.gz", prior.NINE),
                                           ("extension-result-01/release.csv.gz", EXTENSION)]],
                     verify_integrity=True)
    out = target[prior.KEYS].copy()
    out["nine"] = nine.loc[target.index]
    for lag in LAGS:
        for idx, row in query[query.lag.eq(lag)].iterrows():
            gid = row.original
            inputs = target.loc[gid, list(trial.nine.NAMES)].to_dict()
            previous = dict(inputs=inputs, full=nine.at[gid], route="unanimous")
            extra = {**rates.loc[idx].to_dict(), **logit(offsets.loc[idx]).to_dict()}
            p, half, _ = trial.predict(previous, extra, mix)
            out.at[gid, f"reference{lag}"] = p
            out.at[gid, f"half{lag}"] = half
    np.testing.assert_allclose(out[["reference0", "half0"]], actual[["reference", "half"]], atol=1e-10, rtol=0)
    report = scores(out, ["likelihood", *out.columns[4:]])
    for name, stats in report.items():
        if name[-1].isdigit():
            base = out[name[:-1]+"0"]
            changed = out[name].ge(.5).ne(base.ge(.5))
            stats["changed"] = int(changed.sum())
            stats["mean_absolute_shift"] = float((out[name]-base).abs().mean())
        print(name, stats["correct"], stats.get("changed"), stats["log_loss"])
    dest.mkdir(exist_ok=False)
    out.to_csv(dest/"predictions.csv.gz", compression={"method":"gzip", "mtime":0})
    (dest/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
