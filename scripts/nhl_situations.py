"""Measure the value of strength-specific production, travel and conversion signals."""

import argparse
import hashlib
import os
from pathlib import Path

import pandas as pd

from scripts.offseason_replay import verify
from scripts.rating_lab import analyze, load, replay, save, variants
from services.hockey_ratings import alternative
from services.nhl_situations import CLOCK, COLUMNS, CONVERSION, EVEN, POWER, context, observations
from services.schedule_strength import adjusted


def plans():
    standard = variants("nhl")
    result = {}
    for tag, key in (("team", "single"), ("slow", "replace_slow_win"), ("linked", "linked")):
        cols = standard[key]
        for name, extra in (
            ("even", EVEN),
            ("power", POWER),
            ("finishing", CONVERSION),
            ("clock", CLOCK),
            ("penalties", POWER + CLOCK + ["clock_special"]),
            ("all", EVEN + POWER + CONVERSION + CLOCK),
        ):
            result[tag + "_" + name] = cols + extra
        replace = [k for k in cols if k not in ("xg_even", "xg_all")]
        result[tag + "_situations"] = replace + ["adjusted_quality", "special_net", "opportunity"]
        result[tag + "_credit"] = replace + ["shot_credit", "special_net"]
    return result


def run(root, dest):
    manifest = verify(root)
    source = "snapshots/2026-12-14/moneypuck.csv.gz"
    digest = hashlib.sha256((root / source).read_bytes()).hexdigest()
    if f"{digest}  {source}" not in (root / "manifest-20261216.sha256").read_text().splitlines():
        raise ValueError("Unexpected MoneyPuck archive")
    manifest[source] = digest
    bundle, frame, ref = load(root, "nhl")
    games = bundle["games"]
    observed = observations(pd.read_csv(root / source, usecols=COLUMNS), games, bundle["quality"])
    frame = frame.join(context(games, observed)).join(adjusted(games)).join(alternative(games))
    dest.mkdir(parents=True, exist_ok=False)
    data = replay(frame, ref, plans())
    report = analyze(data)
    report["coverage"] = len(observed)
    report["credit"] = "NHL and MoneyPuck.com"
    data.to_csv(dest / "nhl.csv.gz", compression={"method": "gzip", "mtime": 0})
    save(dest, manifest, {"nhl": report})
    print(len(observed), report["choice"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest)
