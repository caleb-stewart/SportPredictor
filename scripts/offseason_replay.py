"""Audit frozen V4 inputs and test home advantage, skater continuity and inherited ratings."""

import argparse
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.compare_hockey_history import load_games, paired_interval
from scripts.train_hockey_v4 import estimate, scores
from services.hockey_v4 import features
from services.offseason import POLICIES, adjust_home, checked_roster, replay_ratings
from services.skater_value import scoring_box

METHODS = [*POLICIES, "home", "home_fade10", "all_three"]


def verify(root):
    manifest = {}
    for line in (root / "manifest-20261216.sha256").read_text().splitlines():
        digest, key = line.split("  ", 1)
        manifest[key] = digest
    required = [
        "baseline/games.csv",
        *[str(p.relative_to(root)) for p in (root / "baseline").glob("nhl-????.csv")],
    ]
    for league in ("whl", "nhl"):
        required.extend(
            f"models/20261214/{league}/{name}"
            for name in ("private.joblib", "development.csv", "evaluation.csv")
        )
    for name in required:
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != manifest[name]:
            raise ValueError(f"Archive mismatch: {name}")
    return {name: manifest[name] for name in sorted(required)}


def validate_games(games):
    if games.game_id.duplicated().any() or not games.game_date.is_monotonic_increasing:
        raise ValueError("Invalid game sequence")
    if not games.home_goal_count.gt(games.away_goal_count).eq(games.home_win).all():
        raise ValueError("Incorrect outcomes")
    if not (games.game_date.dt.year - games.game_date.dt.month.lt(7).astype(int)).eq(games.year).all():
        raise ValueError("Wrong season")
    if games.game_date.max() > pd.Timestamp("2026-12-14"):
        raise ValueError("Beyond frozen study date")
    for s in ("home", "away"):
        if not (
            games[s + "_team_id"].gt(0)
            & games[s + "_shots_on_goal_total"].gt(0)
            & games[s + "_goal_count"].ge(0)
        ).all():
            raise ValueError("Invalid team or totals")


def rosters(root, league, games, source=None, *, scoring=False, earlier=False):
    d = root / "daily/20261214"
    boxes = {}
    audit = Counter()
    rejected = {}
    sources = {}
    names = defaultdict(set)
    appearances = Counter()
    start = 2021 if earlier else 2023
    for g in games[games.year >= start].itertuples():
        paths = [
            p
            for kind in (["earlier"] if g.year < 2023 else ["players", "history"])
            if (p := d / kind / league / f"{g.game_id}.json").exists()
        ]
        if source is not None and str(g.game_id) not in source:
            continue
        if len(paths) > 1:
            raise ValueError("Duplicate box")
        if not paths:
            audit["missing"] += 1
            continue
        raw = paths[0].read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        sources[str(g.game_id)] = sha
        box = json.loads(raw)
        lineup, reason = checked_roster(g, box, league)
        if lineup and scoring:
            lineup = scoring_box(box)
            if not lineup:
                reason = "points"
        audit[reason] += 1
        if lineup:
            boxes[g.game_id] = lineup
            # Audit only. Future name changes must not revise a past forecast.
            for side in ("home", "away"):
                for player in box[side]["skaters"]:
                    name = (
                        unicodedata.normalize("NFKD", player["name"])
                        .encode("ascii", "ignore")
                        .decode()
                        .lower()
                    )
                    tokens = re.sub("[^a-z ]", "", name).split()
                    if tokens:
                        names[player["id"]].add(tokens[-1])
                    appearances[g.game_date, player["id"]] += 1
        else:
            rejected[str(g.game_id)] = reason
    if source is not None:
        if sources != source:
            raise ValueError("Box snapshot changed")
        audit["missing"] = int((games.year >= start).sum()) - len(sources)
    identity = {
        "skater_ids": len(names),
        "surname_flags": sum(len(v) > 1 for v in names.values()),
        "same_day_flags": sum(n > 1 for n in appearances.values()),
    }
    return boxes, {"coverage": dict(audit), "rejected": rejected, "identity": identity}, sources


def predictions(games, bundle, roster, reference):
    league = bundle["league"]
    cols = bundle["columns"][bundle["challenger"]]
    ratings = replay_ratings(games, roster)
    x = features(games, league, bundle["quality"], bundle["goalies"])
    fixed = games.set_index("game_id")[["game_date", "year", "home_win", "home_team_id", "away_team_id"]]
    core = ["elo", "goals", "shots"]
    np.testing.assert_allclose(ratings[[f"reference_{c}" for c in core]], x[core], atol=1e-10, rtol=0)
    methods = list(POLICIES)
    if league == "whl":
        # Sensitivity test only. Skip optional special-team updates on flagged
        # games rather than invent a different power-play denominator.
        clean = games.copy()
        mask = clean.away_power_play_percentage.gt(1) | clean.home_power_play_percentage.gt(1)
        clean.loc[mask, "away_power_play_percentage"] = np.nan
        alt = features(clean, league)
        methods.append("skip_flagged")
    out = []
    for year in range(2015, 2027):
        train = fixed[fixed.year < year]
        test = fixed[fixed.year == year].copy()
        if train.game_date.max() >= test.game_date.min():
            raise ValueError("Training crossed target boundary")
        model = estimate(bundle["challenger"]).fit(x.loc[train.index, cols], train.home_win)
        for name in methods:
            active = model
            if name == "skip_flagged":
                active = estimate(bundle["challenger"]).fit(alt.loc[train.index, cols], train.home_win)
                inputs = alt.loc[test.index, cols].copy()
            else:
                inputs = x.loc[test.index, cols].copy()
                inputs[core] = ratings.loc[test.index, [f"{name}_{k}" for k in core]].values
            test[name] = active.predict_proba(inputs)[:, 1]
        out.append(test)
    data = pd.concat(out)
    if not data.index.equals(reference.index) or not data[["year", "game_date", "home_win"]].equals(
        reference[["year", "game_date", "home_win"]]
    ):
        raise ValueError("Different reference games")
    np.testing.assert_allclose(data.reference, reference[bundle["challenger"]], rtol=0, atol=1e-10)
    data["home"] = adjust_home(data, "reference")
    data["home_fade10"] = adjust_home(data, "fade10")
    data["all_three"] = adjust_home(data, "turnover_fade10")
    return data.join(ratings[["home_games", "away_games", "home_share", "away_share"]])


def metrics(frame, labels):
    if frame.empty or frame.home_win.nunique() < 2:
        return {"games": len(frame)}
    details = scores(frame, labels)
    for name in labels:
        hits = frame[name].ge(0.5).eq(frame.home_win)
        original = frame.reference.ge(0.5).eq(frame.home_win)
        details[name].update(gained=int((hits & ~original).sum()), lost=int((original & ~hits).sum()))
    result = {
        "games": len(frame),
        "scores": details,
        "home_win_rate": frame.home_win.mean(),
        "expected": frame.reference.mean(),
        "home_probability": {k: float(frame[k].mean()) for k in labels},
    }
    if frame.game_date.dt.to_period("W").nunique() >= 8:
        result["paired"] = {k: paired_interval(frame, "reference", k) for k in labels if k != "reference"}
    return result


def summarize(data):
    labels = METHODS + (["skip_flagged"] if "skip_flagged" in data else [])
    both = data.home_share.notna() & data.away_share.notna()
    early = (data.home_games < 20) & (data.away_games < 20)
    current = data.year >= 2025
    report = {
        "development": metrics(data[~current], labels),
        "evaluation": metrics(data[current], labels),
        "early": metrics(data[current & early], labels),
        "eligible": metrics(data[current & both], labels),
        "eligible_early": metrics(data[current & early & both], labels),
        "years": {},
    }
    for year, frame in data.groupby("year"):
        matched = frame.dropna(subset=["home_share", "away_share"])
        shares = (
            pd.concat(
                [
                    frame[[s + "_team_id", s + "_share"]].set_axis(["team", "share"], axis=1)
                    for s in ("home", "away")
                ]
            )
            .dropna()
            .drop_duplicates()
        )
        if shares.team.duplicated().any():
            raise ValueError("Continuity revised after season opening")
        first = frame[(frame.game_date.dt.month >= 7) & (frame.game_date.dt.strftime("%m%d") <= "1214")]
        favorites = first[first.reference >= 0.7]
        report["years"][str(year)] = {
            "games": len(frame),
            "matched": len(matched),
            "teams_with_continuity": len(shares),
            "teams": int(pd.concat([frame.home_team_id, frame.away_team_id]).nunique()),
            "returning_share": float(shares.share.mean()) if len(shares) else None,
            "home_early": metrics(first, labels),
            "full": metrics(frame, labels),
            "strong_home": metrics(favorites, labels),
            "both": metrics(matched, labels),
        }
    return report


def run(root, dest, source=None):
    manifest = {"baseline": verify(root), "boxes": {}}
    result = {}
    dest.mkdir(parents=True, exist_ok=False)
    for league in ["whl", "nhl"]:
        directory = root / "models/20261214" / league
        bundle = joblib.load(directory / "private.joblib")
        _, games = load_games(root / "baseline", league)
        validate_games(games)
        pd.testing.assert_frame_equal(games, bundle["games"])
        boxes, audit, sources = rosters(root, league, games, source["boxes"][league] if source else None)
        manifest["boxes"][league] = sources
        reference = pd.concat(
            [
                pd.read_csv(directory / f"{name}.csv", parse_dates=["game_date"], index_col="game_id")
                for name in ["development", "evaluation"]
            ]
        )
        data = predictions(games, bundle, boxes, reference)
        data.to_csv(dest / f"{league}.csv.gz", compression={"method": "gzip", "mtime": 0})
        flagged = games.loc[
            games.away_power_play_percentage.gt(1) | games.home_power_play_percentage.gt(1), "game_id"
        ]
        raw = pd.read_csv(root / "baseline/games.csv")
        excluded = raw[raw.league_id.eq({"whl": 1, "nhl": 4}[league]) & ~raw.game_id.isin(games.game_id)]
        result[league] = {
            "excluded_schedule_ids": excluded.game_id.tolist(),
            "inputs": len(games),
            "flagged_power_play": flagged.tolist(),
            "audit": audit,
            "source": "NHL and MoneyPuck.com" if league == "nhl" else "HockeyTech",
            **summarize(data),
        }
        print(league, audit["coverage"], len(data), flush=True)
    if source is not None and manifest != source:
        raise ValueError("Input manifest mismatch")
    for key, value in [("inputs", manifest), ("report", result)]:
        (dest / f"{key}.json").write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest, json.loads(args.inputs.read_text()) if args.inputs else None)
