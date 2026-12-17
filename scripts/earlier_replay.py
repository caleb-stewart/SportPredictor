"""Does a longer skater history improve game picks against two team-only controls?"""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.compare_hockey_history import load_games, paired_interval
from scripts.development_replay import load_reports
from scripts.offseason_replay import rosters, validate_games, verify
from scripts.season_replay import groups, replay
from scripts.season_trial import summarize
from services.hockey_season import season_features
from services.hockey_v4 import features
from services.player_development import fit_recent, growth, newcomer_rate, omissions, rolling, team_lines


def team_controls(root, league):
    directory = root / "models/20261214" / league
    model = joblib.load(directory / "private.joblib")
    _, games = load_games(root / "baseline", league)
    validate_games(games)
    pd.testing.assert_frame_equal(games, model["games"])
    rows = pd.concat(
        [
            pd.read_csv(directory / f"{s}.csv", index_col="game_id", parse_dates=["game_date"])
            for s in ("development", "evaluation")
        ]
    )
    target = rows.loc[rows.year >= 2021, ["game_date", "year", "home_win", model["challenger"]]].rename(
        columns={model["challenger"]: "v4"}
    )
    frame = (
        games.set_index("game_id")[["game_date", "year", "home_win"]]
        .join(features(games, league, model["quality"], model["goalies"]))
        .join(season_features(games))
    )
    sample = games[games.year >= 2021]
    if not target.index.equals(pd.Index(sample.game_id)):
        raise ValueError("Incomplete schedule")
    return sample, replay(frame, target, {"season": groups(league)["season"]})


def inputs(games, boxes, control, seasons, league):
    frame = control.copy()
    frame["usable"] = False
    frame["age_prior"] = frame["plain_prior"] = 0.0
    coverage = {}
    for year, rows in games.groupby("year"):
        # Only completed prior seasons can supply player development.
        # Preserve the original training window for the comparison years.
        pool = {k: v for k, v in seasons.items() if k < year and (year < 2023 or k >= 2021)}
        ages, n = growth(pool, year, league)
        if not ages:
            raise ValueError("Insufficient earlier player transitions")
        excluded = omissions(team_lines(games[games.year == year - 1], boxes), seasons[year - 1])
        edges = rolling(rows, boxes, ages, excluded, ({}, {}, {}), newcomer_rate(pool, year))
        for key in ("age_prior", "plain_prior"):
            values = edges[key]
            if values:
                frame.loc[list(values), key] = list(values.values())
        frame.loc[list(edges["usable"]), "usable"] = True
        coverage[int(year)] = {
            "scheduled": len(rows),
            "valid_boxes": int(rows.game_id.isin(boxes).sum()),
            "eligible": len(edges["usable"]),
            "age_pairs": n,
            "omitted": sorted(excluded),
        }
    return frame, coverage


def forecast(frame, coverage):
    # Restrict incomplete seasons only for training later years. Eligibility within
    # a test season must be decided exclusively by the boxes seen before the game.
    complete = {y for y, c in coverage.items() if c["valid_boxes"] >= 0.90 * c["scheduled"]}
    fits = {}
    out = frame.copy()
    for baseline in ("v4", "season"):
        for name, first, col in [
            ("short", 2024, "age_prior"),
            ("long", 2021, "age_prior"),
            ("plain", 2021, "plain_prior"),
        ]:
            label = baseline + "_" + name
            out[label] = frame[baseline]
            for year in (2025, 2026):
                test = frame[(frame.year == year) & frame.usable]
                train = frame[
                    frame.year.isin(complete) & (frame.year >= first) & (frame.year < year) & frame.usable
                ].copy()
                if len(train) < 400 or test.empty or train.game_date.max() >= test.game_date.min():
                    raise ValueError("Unexpected training window")
                train["v4"] = train[baseline]
                slope = float(fit_recent(train, [col])[0])
                fits.setdefault(label, {})[str(year)] = {
                    "games": len(train),
                    "years": sorted(map(int, train.year.unique())),
                    "weight": slope,
                }
                if slope:
                    out.loc[test.index, label] = expit(logit(test[baseline]) + slope * test[col])
    return out, fits


def compare(frame):
    result = {}
    for baseline in ("v4", "season"):
        labels = [baseline + "_" + kind for kind in ("short", "long", "plain")]
        result[baseline] = summarize(frame, baseline, labels)
        result[baseline]["long_vs_short"] = paired_interval(frame, labels[0], labels[1])
        result[baseline]["age_vs_plain"] = paired_interval(frame, labels[2], labels[1])
    result["season_player_vs_v4"] = paired_interval(frame, "v4", "season_long")
    return result


def run(root, dest, source=None):
    manifest = {"baseline": verify(root), "boxes": {}, "reports": {}}
    result = {}
    dest.mkdir(parents=True, exist_ok=False)
    for league in ("whl", "nhl"):
        games, control = team_controls(root, league)
        boxes, audit, hashes = rosters(
            root, league, games, source["boxes"][league] if source else None, scoring=True, earlier=True
        )
        if audit["identity"]["same_day_flags"]:
            raise ValueError("Conflicting same-day player identities")
        manifest["boxes"][league] = hashes
        seasons, _, pages = load_reports(root / "daily/20261214/development-sources", league, earlier=True)
        manifest["reports"].update(pages)
        frame, coverage = inputs(games, boxes, control, seasons, league)
        data, fits = forecast(frame, coverage)
        recent = data[data.year >= 2025]
        if not np.isfinite(recent.drop(columns="game_date")).all().all():
            raise ValueError("Non-finite predictions")
        result[league] = {
            "coverage": coverage,
            "audit": audit,
            "fits": fits,
            "all": compare(recent),
            "matched": compare(recent[recent.usable]),
            "years": {str(y): compare(f) for y, f in recent.groupby("year")},
            "credit": "Official statistics provided by Western Hockey League (leaguestat.com), powered by HockeyTech.com"
            if league == "whl"
            else "NHL and MoneyPuck.com",
        }
        data.to_csv(dest / f"{league}.csv.gz", compression={"method": "gzip", "mtime": 0})
        print(league, audit["coverage"], "rolling", int(recent.usable.sum()), flush=True)
    if source is not None and manifest != source:
        raise ValueError("Source mismatch")
    for name, obj in [("inputs", manifest), ("report", result)]:
        (dest / f"{name}.json").write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest, json.loads(args.inputs.read_text()) if args.inputs else None)
