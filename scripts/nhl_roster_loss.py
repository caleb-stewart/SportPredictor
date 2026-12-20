"""Evaluate whether recent changes in regular availability and value help NHL picks."""
import argparse
import datetime as dt
import hashlib
import json
import os
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.nhl_consensus_replay import checked
from scripts.nhl_contract_signals import CLAIMS, releases
from scripts.nhl_ice_time import evaluate, matrices, players, summarize_predictions
from scripts.nhl_regulation import load

FIXED = ["latest", "three", "count", "star"]


def regulars(past):
    if len(past) != 12:
        raise ValueError("Need 12 prior rosters")
    count = Counter(player for group in past for player in group)
    for pid, games in count.items():
        if games >= 6:
            yield pid, games/12, int(pid in past[-1]), sum(pid in g for g in past[-3:])/3


def design(games, rosters, valid, reports):
    if not games.game_date.is_monotonic_increasing or games.index.has_duplicates:
        raise ValueError("Unordered games")
    history = defaultdict(lambda: deque(maxlen=12))
    entries, ready = [], np.zeros(len(games), bool)
    for i, g in enumerate(games.itertuples()):
        ready[i] = all(len(history[g.year, tid]) == 12 for tid in (g.home_team_id, g.away_team_id))
        for side, code in enumerate((g.home_team_id, g.away_team_id)):
            previous = history[g.year, code]
            if previous and previous[-1][0] >= g.game_date:
                raise ValueError("Duplicate team date")
            if len(previous) == 12:
                for pid, rate, one, three in regulars([slot for _, slot in previous]):
                    entries.append((i, g.game_date, 1-2*side, pid, rate, one, three))
            if valid[i]:
                previous.append((g.game_date, rosters[side][i]))
    d = pd.DataFrame(entries, columns=["row", "day", "side", "player", "rate", "one", "three"])
    d["player"] = d.player.astype(int)
    d = pd.merge_asof(d, reports.sort_values("available"), left_on="day", right_on="available",
                      by="player", direction="backward")
    amount = d.value.where(d.signed.ge(d.day-pd.DateOffset(years=8)), 3.)
    value = (amount-1).clip(0, 9)
    short = (d.one-d.rate) * d.side
    medium = (d.three-d.rate) * d.side
    design = np.column_stack([np.bincount(d.row, weights=v, minlength=len(games))
                              for v in [short*value, medium*value, short, short*value*amount.ge(6)]])
    return design, ready


def audit(daily):
    records = []
    hashes = {}
    def read(path):
        raw = path.read_bytes()
        hashes[str(path.relative_to(daily))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    for path in sorted((daily/"comparisons").glob("nhl-*.json")):
        pick = read(path)
        issued, observed, start = [dt.datetime.fromisoformat(pick[key]) for key in
                                   ("issued", "roster_observed", "scheduled")]
        if not observed <= issued < start or len(set(pick["prior_ids"])) != len(pick["prior_ids"]):
            raise ValueError("Invalid receipt")
        previous = defaultdict(list)
        for gid in pick["prior_ids"]:
            file = daily/f"players/nhl/{gid}.json"
            if not file.exists():
                file = daily/f"history/nhl/{gid}.json"
            box = read(file)
            if (box["game_id"] != gid or box["game_date"] >= pick["game_date"]
                    or dt.datetime.fromisoformat(box["retrieved"]) > issued):
                raise ValueError("Unknown box at issuance")
            for side in ("home", "away"):
                club = box[side]
                previous[club["id"]].append((box["game_date"], {v["id"] for v in club["skaters"]}))
        for side in ("home", "away"):
            club = pick["teams"][side]
            past = sorted(previous[club["team"]])
            if len(past) != 12 or len(set(d for d, _ in past)) != 12:
                continue
            for player, rate, one, three in regulars([roster for _, roster in past]):
                records.append((player not in club["absent_regulars"], rate, one, three))
    values = np.array(records)
    if not len(values):
        raise ValueError("No observed regulars")
    return dict(files=hashes, observations=len(records), absent=int((values[:, 0] == 0).sum()),
                errors={name: int((values[:, 0] != (values[:, i] >= .5)).sum()) for i, name in
                        enumerate(("twelve", "latest", "three"), 1)})


def run(root, dest):
    games = load(root)
    games = games[games.year >= 2024].copy()
    ids = {}
    groups, valid = matrices(games, players(root/"research/pregame-prices"), player_ids=ids)
    rosters = [[set(ids["skater"][m.indices[a:b]]) for a, b in zip(m.indptr[:-1], m.indptr[1:])]
               for m in groups["skater"]]
    reports = releases(pd.read_parquet(checked(root/"research/nhl-contracts/claims.parquet", CLAIMS)))
    x, ready = design(games, rosters, valid, reports)
    evaluate(games, {"learned": x}, ready)
    for i, name in enumerate(FIXED):
        shift = (.04 if name == "count" else .015)*x[:, i]
        games[name] = np.where(ready, expit(logit(games.likelihood)+shift), games.likelihood)
    result = dict(observed=audit(root/"daily/20261214"))
    print({k:v for k,v in result["observed"].items() if k != "files"})
    periods = [("screen", 2024, 2024), ("recent", 2025, 2026), ("2025", 2025, 2025), ("2026", 2026, 2026)]
    summarize_predictions(games, [*FIXED, "learned"], ready, result, dest, periods=periods)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
