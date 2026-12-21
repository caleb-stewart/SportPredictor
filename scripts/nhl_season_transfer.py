"""Test whether early NHL accuracy and opportunity effects persist later in a season."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.nhl_forward_extension import checked
from scripts.nhl_home_calibration import audit
from scripts.nhl_opportunity_delay import EXPECTED

BASES = ["likelihood", "twelve", "twelve_combined", "half"]
METHODS = ["midpoint", "increasing", "decreasing", "adaptive"]


def design(frame):
    if (frame.index.has_duplicates or not frame.year.is_monotonic_increasing
            or not frame.game_date.is_monotonic_increasing or not frame.home_win.isin([0,1]).all()
            or not ((frame[BASES] > 0) & (frame[BASES] < 1)).all().all()):
        raise ValueError("Incomplete or unordered season")
    data = frame.copy()
    p, q = frame.twelve, frame.twelve_combined
    wins = frame.home_win.eq(1)
    log_ratio = np.where(wins, np.log(q)-np.log(p), np.log1p(-q)-np.log1p(-p))
    daily = pd.DataFrame(dict(year=frame.year, date=frame.game_date, games=1, log_ratio=log_ratio))
    sums = daily.groupby(["year","date"])[["games","log_ratio"]].sum()
    past = sums.groupby(level=0).cumsum().groupby(level=0).shift(fill_value=0)
    earlier = daily[["year","date"]].join(past, on=["year","date"], validate="many_to_one")
    ramp = np.minimum(earlier.games/1200, 1.)
    for k, w in zip(METHODS[:-1], (.5, ramp, 1-ramp), strict=True):
        data["twelve_"+k] = expit(logit(p)+w*(logit(q)-logit(p)))
    data["weight"] = expit(earlier.log_ratio)
    data["twelve_adaptive"] = p+data.weight*(q-p)
    return data


def opening(data, split=584):
    report = {}
    for season, rows in data.groupby("year"):
        rows = rows.reset_index().sort_values(["game_date","game_id"])
        parts = [rows.iloc[:split], rows.iloc[split:], rows]
        if len(rows) <= split:
            raise ValueError("Incomplete year")
        result = {}
        for k in BASES:
            result[k] = [int(x[k].ge(.5).eq(x.home_win).sum()) for x in parts]
        report[int(season)] = dict(games=[len(x) for x in parts], correct=result)
    return report


def run(root, dest):
    path = checked(root/"research/home-pp-01/predictions.csv.gz", EXPECTED)
    frame = pd.read_csv(path, index_col="game_id", parse_dates=["game_date"])
    out = design(frame)
    report = audit(out, ["twelve"], METHODS)
    report["seasons"] = opening(out[out.year.between(2018,2025)])
    for start in (2018, 2021):
        series = [r for year,r in report["seasons"].items() if year >= start]
        games = np.array([r["games"] for r in series])
        summary = {}
        for key in BASES:
            correct = np.array([r["correct"][key] for r in series])
            hits = 100*correct >= 62*games
            summary[key] = dict(correct=correct.sum(axis=0).tolist(), games=games.sum(axis=0).tolist(),
                                met=hits.sum(axis=0).tolist(), both=int((hits[:,0] & hits[:,1]).sum()))
        report[f"since{start}"] = summary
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
