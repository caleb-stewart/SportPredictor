"""Stress test the twelve-input opportunity correction with dated read-only queries."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts import nhl_expanded_inputs as prepare, nhl_feed_delay as delay
from scripts import nhl_home_opportunities as pp, nhl_reduced_inputs as reduced
from scripts.forecast_audit import simultaneous
from scripts.nhl_forward_extension import checked, read, KEYS
from scripts.nhl_ice_time import correction
from scripts.train_hockey_v4 import scores

EXPECTED = "f546bb047a7ca917a272c6973d1ca60ad4a5304f875b6269b3d55c7fceff870f"
TWELVE = "c6c5eb9efbc52a0b7c02927647916d44cc612b9bb33f0ac3e6c75ac0df3d77b8"


def shifts(rows, matrix, ready, base, query):
    train = rows.year.lt(2026).to_numpy() & ready
    test = rows.index.get_indexer(query.index)
    if (test < 0).any() or not rows.iloc[test].year.eq(2026).all() or train.sum() < 500:
        raise ValueError("Missing forecast or training games")
    if rows.game_date[train].max() >= query.game_date.min():
        raise ValueError("Season overlap")
    result = correction(matrix[train], matrix[test], rows.loc[train, base].to_numpy(),
                        rows.loc[train, "home_win"].to_numpy())
    return np.where(ready[test], result, 0.)


def pooled(members, nine, spec):
    if list(members.columns) != spec["members"]:
        raise ValueError("Unexpected input order")
    values = members.to_numpy()
    weights = np.asarray(spec["weights"]["2026"])
    if not ((values > 0) & (values < 1)).all() or not np.isfinite(weights).all():
        raise ValueError("Invalid forecasts")
    agree = (values >= .5).all(axis=1) | (values < .5).all(axis=1)
    return np.where(agree, nine, expit(logit(values) @ weights))


def project(frame, boxes, calls, query, twelve):
    q = query.copy()
    q["twelve"] = twelve
    rows = pd.concat([frame, q], verify_integrity=True).sort_values("game_date", kind="stable")
    volume, advantage, projection, ready = pp.design(rows, boxes, calls)
    favorite = volume[:, :1]*logit(rows.twelve.to_numpy())[:, None]
    matrix = np.column_stack([volume, advantage, favorite, projection])
    return expit(logit(twelve)+shifts(rows, matrix, ready, "twelve", query))


def rebuild(root):
    folder = root/"research"
    spec = read(folder/"reduced-01/report.json", TWELVE)
    frame, boxes, calls = pp.load(root)
    target = frame[frame.year.eq(2026)]
    query = delay.queries(target)
    rows = read(folder/"expanded/slates/2026-12-21.json", pp.calibration.SLATE)
    _, recent, fixtures = prepare.build_frame(root, rows, "2026-12-21")
    x, _, games, observed, quality = prepare.rating_data(root, recent, fixtures, {})
    delayed = delay.team_features(games, observed, quality, query)
    q = x.loc[query.original].set_axis(query.index)
    q[delayed.columns] = delayed
    q["home_win"] = np.nan
    rates = prepare.fit_ratings(pd.concat([x[x.year < 2026], q]))
    history = reduced.history(root)
    past = pp.power.sources(root)
    events, _ = prepare.events.boxes(root, past)
    full = pd.concat([frame, query], verify_integrity=True).sort_values("game_date", kind="stable")
    inputs, enough = prepare.shots.histories(full, events, ("discipline",))
    delta = shifts(full, inputs["discipline"], enough, "likelihood", query)
    members = history.loc[query.original, reduced.MEMBERS].set_axis(query.index)
    members[prepare.RATINGS] = rates.loc[query.index]
    members["discipline"] = expit(logit(members.likelihood)+delta)
    zero = query.lag.eq(0)
    np.testing.assert_allclose(members[zero], history.loc[target.index, reduced.MEMBERS], atol=1e-10, rtol=0)
    twelve = pooled(members, frame.loc[query.original, "nine"].to_numpy(), spec)
    adjusted = project(frame, boxes, calls, query, twelve)
    out = target[KEYS].copy()
    for lag in delay.LAGS:
        use = query.lag.eq(lag).to_numpy()
        np.testing.assert_array_equal(query.original[use], target.index)
        out[f"twelve{lag}"] = twelve[use]
        out[f"adjusted{lag}"] = adjusted[use]
    expected = pd.read_csv(checked(folder/"home-pp-01/predictions.csv.gz", EXPECTED), index_col="game_id")
    np.testing.assert_allclose(out[["twelve0","adjusted0"]],
                               expected.loc[out.index, ["twelve","twelve_combined"]], atol=1e-10, rtol=0)
    return out


def run(root, dest):
    out = rebuild(root)
    methods = list(out.columns[len(KEYS):])
    report = dict(intervals=simultaneous(out, "likelihood", methods))
    for label, data in [("total", out), *out.groupby(out.game_date.dt.strftime("%Y-%m"))]:
        stats = scores(data, ["likelihood", *methods])
        for k in methods:
            hit = data[k].ge(.5).eq(data.home_win)
            ref = data.likelihood.ge(.5).eq(data.home_win)
            stats[k].update(changed=int(data[k].ge(.5).ne(data[k[:-1]+"0"].ge(.5)).sum()),
                            fixed=int((hit & ~ref).sum()), lost=int((~hit & ref).sum()))
        print(label, {k:v["correct"] for k,v in stats.items()})
        report[label] = stats
    dest.mkdir(exist_ok=False)
    out.to_csv(dest/"predictions.csv.gz", compression={"method":"gzip","mtime":0})
    (dest/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
