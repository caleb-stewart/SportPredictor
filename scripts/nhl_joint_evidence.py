"""Compare observed winner accuracy across the December 21 NHL studies."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.nhl_forward_extension import KEYS, checked, read
from scripts.nhl_travel_distance import BASES

REFERENCE = "twelve_combined"
ARCHIVES = {
    "scoring-process": (34,
        "14e002056e079aa72c4663b81dec8529e2121e4b6a3dd5bbf5c1e83ae2a1b1dd",
        "2d2d85f47f276173f7c83e4f51ced1f6be12506007316c394816d2ae3dae90cc"),
    "team-depth": (32,
        "9ff2c0d3429d8ca94d563325165c2886e34b2b6ef72bd1b9087daaab5a1ffa53",
        "c5ed0070aa0c73e883665333f4659007a7ed6210df0285b794189739632a6b82"),
    "season-robustness": (10,
        "8491cafec568053c5f4f48a8b87d16a7b258c08f406a513fbb64b09cf2f6d210",
        "956d1815738fd8d10ba22e6645501968832442016d97a189c4d9cfc0bb42e152"),
    "skater-penalties": (20,
        "689f669b95497f6c24edf8ec29630e24ba09bda4121852153ed098c34628272a",
        "badcf35486162153ef4b3e95b158e0ce9eeaa0d14646cb1d2b562d28e63809e1"),
    "roster-opportunities": (5,
        "fbb8eeeaf7869f4737e55ca0479f51df9a315083dd8a9388612dbb43128b347e",
        "f2572a4bfc4a13d5406ad967dfa1f45ab1c4058ea1e68fdd54304c105623f63e"),
}
PERIODS = {"screen":(2018, 2021), "check":(2022, 2024), "recent":(2025, 2026),
           "2025":(2025, 2025), "2026":(2026, 2026)}


def load(root):
    frame = None
    keep = KEYS[:3]+BASES
    for study, (size, digest, sha) in ARCHIVES.items():
        folder = root/"research"/(study+"-01")
        scores = read(folder/"report.json", sha)
        data = pd.read_csv(checked(folder/"predictions.csv.gz", digest), index_col="game_id",
                           parse_dates=["game_date"])
        if frame is None:
            frame = data[keep].copy()
        pd.testing.assert_frame_equal(frame[keep], data[keep])
        names = list(scores["recent"]["intervals"])
        if len(names) != size or data.index.has_duplicates:
            raise ValueError("Unexpected model count or duplicate games")
        for label, years in PERIODS.items():
            group = data[data.year.between(*years)]
            counts = group[names].ge(.5).eq(group.home_win, axis=0).sum()
            records = {k:v["correct"] for models in scores[label]["scores"].values()
                       for k, v in models.items() if k in names}
            if records != counts.to_dict():
                raise ValueError(f"Changed scores in {study} {label}")
        frame = frame.join(data[names].add_prefix(study+"/"), validate="one_to_one")
    return frame


def compare(rows, columns):
    p = rows[columns]
    if not ((p > 0) & (p < 1)).all().all() or not rows.home_win.isin([0, 1]).all():
        raise ValueError("Need complete probabilities and outcomes")
    y = rows.home_win.to_numpy()[:, None]
    hit = p.ge(.5).eq(rows.home_win, axis=0)
    weekly = hit.assign(games=1).groupby(rows.game_date.dt.to_period("W")).sum().to_numpy(float)
    n = len(weekly)
    if n < 8:
        raise ValueError("Need at least eight calendar weeks")
    draws = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=10000)@weekly
    deviations = draws[:, :-1]/draws[:, [-1]]-hit.mean().to_numpy()
    delta = deviations-deviations[:, [columns.index(REFERENCE)]]
    absolute, paired = (np.quantile(np.abs(v).max(axis=1), .95) for v in (deviations, delta))
    z = p.to_numpy()
    result = pd.DataFrame(dict(correct=hit.sum(), accuracy=hit.mean(), games=len(p), weeks=n,
                               brier=((z-y)**2).mean(axis=0),
                               log_loss=-np.log(np.where(y == 1, z, 1-z)).mean(axis=0),
                               confidence=np.maximum(z, 1-z).mean(axis=0)))
    result["low"] = (result.accuracy-absolute).clip(lower=0)
    result["high"] = (result.accuracy+absolute).clip(upper=1)
    gain = result.accuracy-result.at[REFERENCE, "accuracy"]
    result["gain_low"] = gain-paired
    result["gain_high"] = gain+paired
    result.loc[REFERENCE, ["gain_low", "gain_high"]] = 0.
    result["improved"] = ((gain > 0) & (result.brier < result.at[REFERENCE, "brier"])
                          & (result.log_loss < result.at[REFERENCE, "log_loss"]))
    return result


def run(root, dest):
    frame = load(root)
    keys = list(frame.columns[3:])
    tables = {}
    summary = {}
    for label, years in PERIODS.items():
        group = frame[frame.year.between(*years)]
        t = tables[label] = compare(group, keys)
        variants = t.drop(index=BASES)
        best = variants.loc[variants.correct.idxmax()]
        summary[label] = dict(name=best.name, best=best.to_dict(),
                              reached=int((variants.accuracy >= .62).sum()),
                              supported=int((variants.low >= .62).sum()),
                              improved=int(variants.improved.sum()))
        print(label, summary[label])
    good = pd.concat([tables[k].improved for k in ("screen", "check", "recent")], axis=1).all(axis=1)
    summary["consistent"] = good.index[good].difference(BASES).tolist()
    print("Consistent", summary["consistent"])
    dest.mkdir(exist_ok=False)
    pd.concat(tables, names=["period", "model"]).to_csv(dest/"comparison.csv")
    (dest/"report.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
