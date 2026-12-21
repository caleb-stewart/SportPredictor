"""Compare a 12-member rule with the existing fallback during shot-feed outages."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts import nhl_december_replay as extension, nhl_evidence_audit as evidence
from scripts import nhl_forward_extension as prior
from scripts.forecast_audit import simultaneous
from scripts.nhl_disagreement import fit
from scripts.nhl_home_special_teams import EXTENSION, sources
from scripts.train_hockey_v4 import scores
from services.nhl_combination import NAMES

MEMBERS = [*NAMES, "replace_slow_win", "slow_credit", "discipline"]
ALTERNATIVES = ["twelve", "power"]
METHODS = ["likelihood", "nine", *ALTERNATIVES, "reference", "half"]


def history(root):
    original = sources(root)
    inputs = evidence.load(root)
    old = evidence.forecast(inputs)
    pd.testing.assert_frame_equal(original[prior.KEYS], old[prior.KEYS], check_dtype=False, check_exact=False)
    old = old.join(original[[k for k in MEMBERS if k != "likelihood"]], validate="one_to_one")
    old["overall"] = logit(inputs.overall)-logit(inputs.likelihood)
    parts = []
    for path, checksum in [("live-combination-01/predictions.csv.gz", prior.NINE),
                           ("extension-result-01/release.csv.gz", EXTENSION)]:
        data = pd.read_csv(prior.checked(root/"research"/path, checksum), parse_dates=["game_date"],
                           index_col="game_id")
        parts.append(data)
    nine = pd.concat(parts, verify_integrity=True)
    pd.testing.assert_frame_equal(old[prior.KEYS], nine[prior.KEYS], check_dtype=False, check_exact=False)
    old["nine"] = nine.full
    new, _ = extension.reconstruct_table(root, root/"research/dec21/rebuild", include_inputs=True)
    new["discipline"] = expit(logit(new.likelihood)+new.discipline)
    columns = ["year", "game_date", "home_win", "nine", "reference", "half", "overall", *MEMBERS]
    return pd.concat([old[columns], new[columns]], verify_integrity=True)


def predictions(frame):
    p = frame[MEMBERS].to_numpy()
    if (not ((p > 0) & (p < 1)).all() or not np.isfinite(frame.overall).all()
            or not frame.year.is_monotonic_increasing or not frame.game_date.is_monotonic_increasing
            or frame.index.has_duplicates or not frame.home_win.isin([0, 1]).all()
            or not frame.nine.between(0, 1, inclusive="neither").all()):
        raise ValueError("Incomplete or unordered comparison")
    x = logit(p)
    y = frame.home_win.to_numpy()
    years = frame.year.to_numpy()
    out = frame[[*prior.KEYS, "nine", "reference", "half"]].copy()
    out["twelve"] = out.nine
    out["power"] = out.nine
    weights = {}
    split = ~((p >= .5).all(axis=1) | (p < .5).all(axis=1))
    for year in sorted(set(years)):
        past, current = years < year, years == year
        if past.sum() < 500:
            continue
        if frame.game_date[past].max() >= frame.game_date[current].min():
            raise ValueError("Season overlap")
        w = fit(x[past], y[past])
        weights[int(year)] = w.tolist()
        take = current & split
        out.loc[take, "twelve"] = expit(x[take]@w)
        out.loc[current, "power"] = expit(logit(out.twelve[current])+.5*frame.overall[current])
    return out, weights


def audit(out):
    report = {}
    for key, lo, hi in [("screen", 2018, 2021), ("check", 2022, 2024), ("recent", 2025, 2026),
                        ("2025", 2025, 2025), ("2026", 2026, 2026)]:
        group = out[out.year.between(lo, hi)]
        stats = scores(group, METHODS)
        base = stats["nine"]
        if key == "screen":
            choices = [m for m in ALTERNATIVES if stats[m]["correct"] >= base["correct"]
                       and all(stats[m][k] < base[k] for k in ("brier", "log_loss"))]
            report["choice"] = min(choices, key=lambda m:(-stats[m]["correct"],stats[m]["log_loss"],m),
                                    default="nine")
        choice = stats[report["choice"]]
        report[key] = dict(scores=stats, intervals=simultaneous(group, "nine", ALTERNATIVES),
                           improved=choice["correct"] > base["correct"] and
                           all(choice[m] < base[m] for m in ("brier", "log_loss")))
        print(key, report["choice"], {k:v["correct"] for k,v in stats.items()})
    report["eligible"] = report["check"]["improved"] and report["recent"]["improved"]
    return report


def run(root, dest):
    out, weights = predictions(history(root))
    report = audit(out)
    dest.mkdir(exist_ok=False)
    out.to_csv(dest/"predictions.csv.gz", compression={"method":"gzip", "mtime":0})
    (dest/"report.json").write_text(json.dumps(dict(report, weights=weights, members=MEMBERS),
                                              allow_nan=False, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
