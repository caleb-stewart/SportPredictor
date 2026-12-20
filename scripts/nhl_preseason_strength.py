"""Assess archived preseason point expectations with a declining weight."""
import argparse
from collections import Counter
import html
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.forecast_audit import simultaneous
from scripts.nhl_disagreement import MODELS
from scripts.nhl_evidence_audit import load
from scripts.nhl_forward_extension import KEYS, checked
from scripts.nhl_home_special_teams import sources
from scripts.nhl_ice_time import correction
from scripts.train_hockey_v4 import scores

DIGESTS = {
    "past": "7a9360909ba87c04f9f3e68885401ea24afe1523ecb21a5128ba732d16193f20",
    "2022": "1ede09cb52124b9e82ae3a6b7f25aadbaa311d20b0d1a15410fcba77aebabc86",
    "2024": "548ec5d5be13b73fb136360e4df62da93e716104dae8baefd9803dd7eda4de81",
    "alt25": "dd008e29c8b2272cee8f79c9325a901d5bcd6f864bd718992f1e5bc88a8d3625",
    "2026": "f855799fb17ffa2549dc460cd487fbe34ac13083ec4c4725e63a958b6a471af8",
}
TABLES = {
    2018: ("past", 5, 2, "2018-10-01"),
    2019: ("past", 3, 2, "2019-10-01"),
    2020: ("past", 2, 1, "2021-01-13"),
    2021: ("past", 1, 1, "2021-10-08"),
    2022: ("2022", 0, 1, "2022-09-07"),
    2023: ("past", 0, 1, "2023-10-09"),
    2024: ("2024", 0, 1, "2024-10-02"),
    2025: ("alt25", 0, 1, "2025-10-01"),
    2026: ("2026", 0, 1, "2026-09-24"),
}
CODES = dict(zip(
    "Ducks Coyotes Bruins Sabres Flames Hurricanes Blackhawks Avalanche Jackets Stars Wings Oilers Panthers Kings "
    "Wild Canadiens Predators Devils Islanders Rangers Senators Flyers Penguins Sharks Kraken Blues Lightning "
    "Leafs Club Mammoth Canucks Knights Capitals Jets".split(),
    "ANA ARI BOS BUF CGY CAR CHI COL CBJ DAL DET EDM FLA LAK MIN MTL NSH NJD NYI NYR OTT PHI PIT SJS SEA "
    "STL TBL TOR UTA UTA VAN VGK WSH WPG".split(), strict=True))
FIXED = {"quarter": (.25, 25), "half": (.50, 25), "heavy": (.75, 25), "slow": (.50, 50)}
METHODS = ["prior", *FIXED, "learned"]


def table(raw, index, column):
    body = re.findall(r"<table\b[^>]*>(.*?)</table>", raw, re.I | re.S)[index]
    result = {}
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", body, re.I | re.S)[1:]:
        cells = re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", row, re.I | re.S)
        def cell(i):
            return html.unescape(re.sub("<[^>]+>", " ", cells[i])).strip().split()
        club = CODES[cell(0)[-1].rstrip("*")]
        value = float(cell(column)[0])
        if club in result or not 25 <= value <= 140:
            raise ValueError("Duplicate team or invalid total")
        result[club] = value
    return result


def expectations(folder):
    raw = {name: checked(folder/(name+".html"), digest).read_text() for name, digest in DIGESTS.items()}
    values = {}
    for year, (source, index, column, _) in TABLES.items():
        totals = table(raw[source], index, column)
        if len(totals) != (31 if year < 2021 else 32):
            raise ValueError("Incomplete season")
        length = {2020: 56, 2026: 84}.get(year, 82)
        values[year] = {team: total/length for team, total in totals.items()}
    return values


def inputs(frame, values):
    if frame.index.has_duplicates or not frame.game_date.is_monotonic_increasing:
        raise ValueError("Unordered games")
    n, z, available = np.zeros((3, len(frame)))
    counts = Counter()
    seen = set()
    for i, g in enumerate(frame.itertuples()):
        h, a = g.home_team, g.away_team
        if h == a or any((g.game_date, t) in seen for t in (h, a)):
            raise ValueError("Ambiguous schedule")
        n[i] = (counts[g.year, h]+counts[g.year, a])/2
        for t in (h, a):
            seen.add((g.game_date, t))
            counts[g.year, t] += 1
        if g.game_date > pd.Timestamp(TABLES[g.year][3]):
            available[i] = 1
            z[i] = .16 + 2*(values[g.year][h]-values[g.year][a])
    return n, z, available.astype(bool)


def predict(frame, base, n, prior, available):
    result = frame[KEYS[:3]].copy()
    result["base"] = frame[base]
    z = logit(result.base.to_numpy())
    result["prior"] = np.where(available, expit(prior), result.base)
    for name, (scale, duration) in FIXED.items():
        shift = (prior-z)*scale*(.5**(n/duration))
        result[name] = np.where(available, expit(z+shift), result.base)
    features = np.column_stack([prior, prior-z, prior*n/40, (prior-z)*n/40])
    result["learned"] = result.base
    for year in sorted(frame.year.unique()):
        train = frame.year.lt(year).to_numpy() & available
        test = frame.year.eq(year).to_numpy() & available
        if train.sum() >= 500 and test.any():
            if frame.game_date[train].max() >= frame.game_date[test].min():
                raise ValueError("Invalid training boundary")
            shift = correction(features[train], features[test], result.base.to_numpy()[train],
                               frame.home_win.to_numpy()[train])
            result.loc[test, "learned"] = expit(z[test]+shift)
    return result


def summarize(out, consensus, n):
    report = {}
    for label, low, high in [("screen", 2018, 2021), ("check", 2022, 2024), ("recent", 2025, 2026),
                             ("2025", 2025, 2025), ("2026", 2026, 2026)]:
        group = out[out.year.between(low, high)]
        stats = scores(group, ["base", *METHODS])
        if label == "screen":
            ref = stats["base"]
            eligible = [k for k in METHODS if stats[k]["correct"] >= ref["correct"]
                        and all(stats[k][m] < ref[m] for m in ("brier", "log_loss"))]
            report["choice"] = min(eligible, key=lambda k: (-stats[k]["correct"], stats[k]["log_loss"], k),
                                   default="base")
        report[label] = dict(scores=stats, intervals=simultaneous(group, "base", METHODS))
        print(label, report["choice"], {k: v["correct"] for k, v in stats.items()})
    recent = out.year.ge(2025)
    report["stage"] = {name: scores(out[recent & mask], ["base", *METHODS])
                       for name, mask in [("early", n < 20), ("mid", (n >= 20) & (n < 50)), ("late", n >= 50)]}
    correct = out.base.ge(.5).eq(out.home_win)
    report["changes"] = {}
    for key in METHODS:
        hit = out[key].ge(.5).eq(out.home_win)
        report["changes"][key] = dict(gained=int((recent & ~correct & hit).sum()),
                                      lost=int((recent & correct & ~hit).sum()),
                                      fixed_shared=int((recent & consensus & ~correct & hit).sum()),
                                      lost_shared=int((recent & consensus & correct & ~hit).sum()))
    return report


def run(root, dest):
    games = sources(root)
    ref = load(root)
    pd.testing.assert_frame_equal(games[KEYS], ref[KEYS], check_dtype=False)
    games["reference"] = ref.reference
    games = games[games.year.ge(2018)]
    values = expectations(root/"research/preseason/source")
    n, prior, ready = inputs(games, values)
    votes = games[MODELS].ge(.5)
    consensus = votes.all(axis=1) | ~votes.any(axis=1)
    report = dict(inputs=DIGESTS, covered=int(ready.sum()), total=len(games))
    dest.mkdir(parents=True, exist_ok=False)
    for base in ("likelihood", "reference"):
        out = predict(games, base, n, prior, ready)
        report[base] = summarize(out, consensus, n)
        out.to_csv(dest/(base+".csv.gz"), compression={"method": "gzip", "mtime": 0})
    (dest/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
