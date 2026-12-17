"""Test prior goalie performance relative to matched MoneyPuck.com team expected goals."""

import argparse
import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path

import joblib
import pandas as pd

from scripts.compare_hockey_history import paired_interval
from scripts.train_hockey_v4 import scores
from scripts.v4_review import model_digest
from services.goalie_rotation import Rotation, choices
from services.hockey_v4 import BASE, FORM, NET, XG, features
from services.trainer import build_base_estimator


def match_quality(path, bundle):
    cols = [
        "gameId",
        "gameDate",
        "situation",
        "home_or_away",
        "shotsOnGoalAgainst",
        "xGoalsAgainst",
        "goalsAgainst",
    ]
    data = pd.read_csv(path, usecols=cols)
    data = data[data.gameId.isin(bundle["quality"]) & data.situation.eq("all")]
    data = data.drop_duplicates(["gameId", "home_or_away"], keep=False)
    eligible = {}
    for gid, rows in bundle["goalies"].items():
        for side in ("H", "R"):
            used = [g for g in rows if g["homeRoad"] == side and g["shotsAgainst"] > 0]
            if len(used) == 1:
                eligible[gid, "HOME" if side == "H" else "AWAY"] = used[0]
    matched = {}
    for r in data.itertuples():
        g = eligible.get((r.gameId, r.home_or_away))
        if (
            g
            and int(g["gameDate"].replace("-", "")) == r.gameDate
            and g["shotsAgainst"] == r.shotsOnGoalAgainst
            and g["goalsAgainst"] == r.goalsAgainst
            and 0 <= r.xGoalsAgainst <= r.shotsOnGoalAgainst
        ):
            matched[r.gameId, g["playerId"]] = r.xGoalsAgainst - r.goalsAgainst
    return matched


def quality_inputs(games, records, matched):
    starts = defaultdict(Rotation)
    appearances = defaultdict(lambda: deque(maxlen=50))
    performance = defaultdict(lambda: deque(maxlen=50))
    out = []
    for date, group in games.groupby("game_date", sort=True):
        day = date.toordinal()
        pending = []
        for game in group.itertuples():
            delta = 0.0
            for letter, side, sign in (("H", game.home_team_id, 1), ("R", game.away_team_id, -1)):
                team = starts[side]
                total = weighted = 0.0
                for candidate in choices(team, appearances, day):
                    prior = [r for r in performance[candidate["pid"]] if 0 < day - r[0] <= 365]
                    value = sum(r[2] for r in prior) / (400 + sum(r[1] for r in prior))
                    total += candidate["v4_weight"]
                    weighted += value * candidate["v4_weight"]
                if total:
                    delta += sign * weighted / total
                pending.extend(
                    (game.game_id, team, g) for g in records.get(game.game_id, []) if g["homeRoad"] == letter
                )
            out.append((game.game_id, delta))
        for gid, team, g in pending:
            pid = g["playerId"]
            if g["gamesStarted"]:
                team.starters.append((day, pid))
            appearances[pid].append((day, g["shotsAgainst"], g["saves"]))
            if (gid, pid) in matched:
                performance[pid].append((day, g["shotsAgainst"], matched[gid, pid]))
    return pd.DataFrame(out, columns=["game_id", "adjusted_save"]).set_index("game_id")


def run(root, dest):
    model_dir = root / "models/20261214/nhl"
    path = model_dir / "private.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest() != model_digest(model_dir):
        raise ValueError("Invalid V4 model")
    bundle = joblib.load(path)
    games = bundle["games"]
    quality = match_quality(root / "snapshots/2026-12-14/moneypuck.csv.gz", bundle)
    records = bundle["goalies"]
    frame = (
        games.set_index("game_id")[["year", "game_date", "home_win"]]
        .join(features(games, "nhl", bundle["quality"], records))
        .join(quality_inputs(games, records, quality))
    )
    common = BASE + FORM + XG
    groups = {
        "rotation": common + NET,
        "adjusted": common + ["adjusted_save"],
        "both": common + NET + ["adjusted_save"],
    }
    out = []
    for y in range(2015, 2027):
        train = frame[(frame.year >= 2010) & (frame.year < y)]
        test = frame[frame.year == y]
        if train.game_date.max() >= test.game_date.min():
            raise ValueError("Overlap")
        part = test[["year", "game_date", "home_win"]].copy()
        for name, cols in groups.items():
            fit = build_base_estimator().fit(train[cols], train.home_win)
            part[name] = fit.predict_proba(test[cols])[:, 1]
        out.append(part)
    picks = pd.concat(out)
    result = {"source": "NHL and MoneyPuck.com", "matched_sides": len(quality), "through": bundle["through"]}
    for label, part in (
        ("development", picks[picks.year < 2025]),
        ("evaluation", picks[picks.year >= 2025]),
        ("2025", picks[picks.year == 2025]),
        ("2026", picks[picks.year == 2026]),
    ):
        stats = scores(part, groups)
        result[label] = {
            "scores": stats,
            "paired": {k: paired_interval(part, "rotation", k) for k in ("adjusted", "both")},
        }
        print(
            label,
            {k: (x["correct"], round(x["log_loss"], 6), round(x["brier"], 6)) for k, x in stats.items()},
        )
    print("Matched sides", len(quality), result["evaluation"]["paired"])
    dest.mkdir(parents=True, exist_ok=False)
    picks.to_csv(dest / "picks.csv")
    (dest / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
