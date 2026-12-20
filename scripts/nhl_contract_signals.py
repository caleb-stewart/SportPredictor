"""Test earlier player contract reports on the entire recent NHL schedule."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts.nhl_consensus_replay import checked
from scripts.nhl_ice_time import evaluate, matrices, players, summarize_predictions, windows
from scripts.nhl_regulation import load

CLAIMS = "05ed80c998ddfb5a7264e296e71419a8a82d35300d75bf0d37e4fc2e48b27daf"
FIXED = ["short", "long", "half", "plus_goalie"]


def releases(claims):
    signed = pd.to_datetime(claims.signed_at, errors="coerce")
    published = pd.to_datetime(claims.published_at, format="mixed", utc=True, errors="coerce")
    available = pd.concat([signed, published.dt.tz_localize(None).dt.normalize()], axis=1).max(axis=1)
    annual = (claims.total_usd / claims.term_years.where(claims.term_years.between(1, 15)))
    amount = claims.aav_usd.fillna(claims.cap_hit_usd).fillna(annual) / 1e6
    valid = (claims.player_id.between(8000000, 8999999) & claims.player_id.mod(1).eq(0)
             & signed.notna() & published.notna() & amount.between(.3, 20)
             & claims.confidence_tier.isin(list("ABCDE")))
    records = pd.DataFrame(dict(player=claims.player_id, signed=signed, published=published, value=amount,
                                tier=claims.confidence_tier, available=available + pd.Timedelta(days=2)))
    records = records[valid].sort_values(["available", "published", "player"])
    best, output = {}, []
    for r in records.itertuples():
        # A later archive of an older contract must not supplant a newer signing.
        rank = (r.signed, -ord(r.tier), r.published)
        if r.player not in best or rank > best[r.player]:
            best[r.player] = rank
            output.append((int(r.player), r.available, r.signed, r.value))
    return pd.DataFrame(output, columns=["player", "available", "signed", "value"])


def projection(games, matrix, ids, reports):
    at = matrix.tocoo()
    obs = pd.DataFrame(dict(player=ids.to_numpy()[at.col].astype(int), day=games.game_date.to_numpy()[at.row],
                            row=at.row, share=at.data))
    obs = pd.merge_asof(obs.sort_values("day"), reports.sort_values("available"), left_on="day",
                        right_on="available", by="player", direction="backward")
    known = obs.signed.ge(obs.day - pd.DateOffset(years=8))

    def sum_rows(values):
        return np.bincount(obs.row, weights=values, minlength=len(games))

    delta = sum_rows((obs.value.where(known, 3.) - 3.) * obs.share)
    return (delta, sum_rows(known*obs.share), sum_rows(known*obs.share.abs()) / 2)


def run(root, dest):
    frame = load(root)
    games = frame[frame.year >= 2024].copy()
    ids = {}
    groups, valid = matrices(games, players(root/"research/pregame-prices"), player_ids=ids)
    lookup, eligible = windows(games, valid)
    reports = releases(pd.read_parquet(checked(root/"research/nhl-contracts/claims.parquet", CLAIMS)))
    coverage, signals = {}, {}
    for name, scale in (("skater", 5), ("goalie", .65)):
        home, away = groups[name]
        for n in (4, 12):
            weight = (lookup[n, 0] @ home + lookup[n, 1] @ away) / scale
            delta, known, covered = projection(games, weight, ids[name], reports)
            signals[name, n] = np.column_stack([delta, known])
            coverage[f"{name}_{n}"] = {int(y): float(covered[eligible & games.year.eq(y)].mean())
                                      for y in sorted(games.year.unique())}
    print("Coverage", coverage, flush=True)
    a, b, c, d = signals.values()
    design = np.hstack([a, b, c, d, a-b, c-d])
    evaluate(games, {"learned": design}, eligible)
    z = logit(games.likelihood)
    for key, shift in zip(FIXED, (.08*a[:, 0], .08*b[:, 0], .04*a[:, 0], .08*a[:, 0]+.03*c[:, 0]), strict=True):
        games[key] = np.where(eligible, expit(z+shift), games.likelihood)
    result = dict(coverage=coverage, releases=len(reports), digest=CLAIMS)
    periods = [("screen", 2024, 2024), ("recent", 2025, 2026), ("2025", 2025, 2025), ("2026", 2026, 2026)]
    summarize_predictions(games, [*FIXED, "learned"], eligible, result, dest, periods=periods)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
