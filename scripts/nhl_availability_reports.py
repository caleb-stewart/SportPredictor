"""Assess explicitly reported pregame NHL player availability on every game."""
import argparse
import json
import os
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.forecast_audit import simultaneous
from scripts.nhl_contract_signals import CLAIMS, releases
from scripts.nhl_disagreement import MODELS
from scripts.nhl_evidence_audit import load
from scripts.nhl_forward_extension import KEYS, checked
from scripts.nhl_home_special_teams import sources
from scripts.nhl_ice_time import matrices, players
from scripts.nhl_roster_loss import regulars
from scripts.train_hockey_v4 import scores

LIVE = "562fe79691355bbd5998a54890c8db65aeac885fa4fca5d6b217c5836603da6d"
FIELDS = ["game_id", "game_date", "season", "team_id", "captured_at", "capture_type",
          "eligible_pregame", "review_required", "player_id", "reported_category", "player_id_resolved"]
NAMES = ["value", "count", "stars", "incremental"]


def accept(g, rows):
    sides = (g.home_team_id, g.away_team_id)
    if (set(rows.team_id) != set(sides) or not rows.game_date.eq(str(g.game_date.date())).all()
            or not rows.capture_type.eq("live").all() or not rows.season.eq(g.year*10000+g.year+1).all()):
        return "identity"
    if not rows.captured_at.str.contains(r"(?:Z|[+-]\d\d:\d\d)$", na=False).all():
        return "timestamp"
    times = pd.to_datetime(rows.captured_at, format="mixed", utc=True, errors="coerce")
    seconds = (pd.Timestamp(g.time_start)-times).dt.total_seconds()
    if not seconds.between(600, 36*3600).all() or (times.groupby(rows.team_id).nunique() != 1).any():
        return "timestamp"
    if (not rows.eligible_pregame.eq(True).all() or not rows.review_required.eq(False).all()
            or not rows.reported_category.isin(["projected", "injured", "scratched", "suspended"]).all()):
        return "flags"
    known = rows.loc[rows.player_id_resolved.eq(True)]
    if (known.player_id.duplicated().any() or not known.player_id.between(8000000, 8999999).all()
            or not known.player_id.mod(1).eq(0).all()):
        return "ambiguous"
    projected = known[known.reported_category.eq("projected")]
    if not projected.groupby("team_id").size().reindex(sides, fill_value=0).between(17, 21).all():
        return "incomplete"
    return {team: {int(v.player_id): int(v.reported_category == "projected")
                   for v in known[known.team_id.eq(team)].itertuples()} for team in sides}


def records(frame, reports):
    accepted, stats = {}, Counter()
    for gid, group in reports.groupby("game_id"):
        if gid not in frame.index:
            stats["outside"] += 1
            continue
        result = accept(frame.loc[gid], group)
        if isinstance(result, str):
            stats[result] += 1
        else:
            stats["matched"] += 1
            accepted[gid] = result
    return accepted, dict(stats)


def observations(frame, reports, rosters, valid):
    if not frame.game_date.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("Invalid fixture order")
    past = defaultdict(lambda: deque(maxlen=12))
    rows, covered, seen = [], np.zeros(len(frame), bool), set()
    for i, g in enumerate(frame.itertuples()):
        teams = (g.home_team_id, g.away_team_id)
        boxes = [past[g.year, team] for team in teams]
        if g.Index in reports and all(len(box) == 12 for box in boxes):
            counts = []
            for side, (box, team) in enumerate(zip(boxes, teams, strict=True)):
                predicted = reports[g.Index][team]
                count = 0
                for pid, rate, last, short in regulars(list(box)):
                    if pid in predicted:
                        rows.append((i, g.game_date, side, int(pid), rate, last, short, predicted[pid]))
                        count += 1
                counts.append(count)
            covered[i] = min(counts) > 0
        for side, (box, team) in enumerate(zip(boxes, teams, strict=True)):
            if (team, g.game_date) in seen:
                raise ValueError("Two games on one date")
            seen.add((team, g.game_date))
            if valid[i]:
                box.append(rosters[side][i])
    return pd.DataFrame(rows, columns=["row", "day", "side", "player", "rate", "last", "short", "available"]), covered


def shifts(size, obs, covered, claims):
    data = pd.merge_asof(obs, claims.rename(columns={"available":"asof"}).sort_values("asof"), left_on="day", right_on="asof",
                         by="player", direction="backward")
    amount = data.value.where(data.signed.ge(data.day-pd.DateOffset(years=8)), 3.)
    value = (amount-1).clip(0, 9)
    direction = 1-2*data.side
    change = (data.available-data.rate)*direction
    extra = (data.available-data.short)*direction
    adjustments = [.015*value*change, .04*change, .015*value*change*amount.ge(6), .015*value*extra]
    return {name: np.where(covered, np.bincount(data.row, weights=v, minlength=size), 0.)
            for name, v in zip(NAMES, adjustments, strict=True)}


def audit(obs, rosters, valid, covered):
    sample = obs[valid[obs.row] & covered[obs.row]]
    played = np.array([v.player in rosters[v.side][v.row] for v in sample.itertuples()])
    return dict(players=len(sample), missed=int((~played).sum()),
                errors={key: int((sample[key].ge(.5) != played).sum()) for key in ["last", "short", "available"]})


def compare(frame, adjustments, covered):
    result = {}
    votes = frame[MODELS].ge(.5)
    same = (votes.all(axis=1) | ~votes.any(axis=1)).to_numpy()
    out = frame[[*KEYS, "reference"]].copy()
    out["covered"] = covered
    for base in ["likelihood", "reference"]:
        methods = []
        for key, shift in adjustments.items():
            name = base + "_" + key
            out[name] = np.where(shift != 0, expit(logit(out[base])+shift), out[base])
            methods.append(name)
        metrics = {}
        for label, group in [("current", out[out.year.eq(2026)]), ("recent", out), ("paired", out[covered])]:
            metrics[label] = dict(scores=scores(group, [base, *methods]),
                                  intervals=simultaneous(group, base, methods))
        correct = out[base].ge(.5).eq(out.home_win)
        metrics["changes"] = {}
        for method in methods:
            hit = out[method].ge(.5).eq(out.home_win)
            metrics["changes"][method] = dict(fixed=int((~correct & hit).sum()), lost=int((correct & ~hit).sum()),
                                              shared_fixed=int((same & ~correct & hit).sum()),
                                              shared_lost=int((same & correct & ~hit).sum()))
        result[base] = metrics
    return out, result


def run(root, dest):
    frame = sources(root)
    ref = load(root)
    pd.testing.assert_frame_equal(frame[KEYS], ref[KEYS], check_dtype=False)
    frame["reference"] = ref.reference
    frame = frame[frame.year >= 2025].copy()
    folder = root / "research"
    reports, stats = records(frame, pd.read_csv(checked(folder / "availability/live.csv.gz", LIVE), usecols=FIELDS))
    ids = {}
    groups, valid = matrices(frame, players(folder / "pregame-prices"), player_ids=ids)
    rosters = [[set(ids["skater"][x.indices[a:b]]) for a, b in zip(x.indptr[:-1], x.indptr[1:])]
               for x in groups["skater"]]
    obs, covered = observations(frame, reports, rosters, valid)
    claims = releases(pd.read_parquet(checked(folder / "nhl-contracts/claims.parquet", CLAIMS)))
    adjustments = shifts(len(frame), obs, covered, claims)
    out, result = compare(frame, adjustments, covered)
    result.update(digest=LIVE, records=stats, covered=int(covered.sum()),
                  player_check=audit(obs, rosters, valid, covered))
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    out.to_csv(dest / "predictions.csv.gz", compression={"method": "gzip", "mtime": 0})
    print(stats, result["covered"], result["player_check"])
    for key in ("likelihood", "reference"):
        print(key, {k:v["correct"] for k,v in result[key]["recent"]["scores"].items()}, result[key]["changes"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
