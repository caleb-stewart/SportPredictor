"""Pregame winner comparisons from historical NHL possession sequences."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.nhl_consensus_replay import checked
from scripts.nhl_ice_time import report
from scripts.nhl_regulation import load
from scripts.nhl_shot_context import histories

DIGEST = "fac03efbe153dcf28dfb2cceebdf289358a4efb7ca0348bb0d2ac81bc5fc90cd"
FIELDS = ("game_id game_date event_id period time_in_period event_type owner_team zone_code "
          "duration desc_key drawn_by_player_id").split()
GROUPS = ("faceoff", "turnover", "contact", "discipline", "pressure")


def audit(events, games):
    x = events[events.game_id.isin(games.index) & events.period.between(1, 4)].copy()
    gid = x.game_id
    clock = x.time_in_period
    times = pd.Series(clock.unique())
    if not times.str.fullmatch(r"[0-1][0-9]:[0-5][0-9]:00|20:00:00").all():
        raise ValueError("Unexpected clock format")
    seconds = dict(zip(times, times.str[:2].astype(int)*60 + times.str[3:5].astype(int), strict=True))
    x["seconds"] = clock.map(seconds)
    x["home"] = x.owner_team.eq(gid.map(games.home_team))
    invalid = (~x.home & x.owner_team.ne(gid.map(games.away_team))
               | x.game_date.ne(gid.map(games.game_date.dt.strftime("%Y-%m-%d")))
               | x.duplicated(["game_id", "event_id"], keep=False) | x.seconds.isna())
    rejected = set(gid[invalid]) | set(games.index.difference(gid))
    goals = x[x.event_type.eq("goal")]
    for side in ("home", "away"):
        score = games[side+"_score"] - (games.period_ending.eq("SO") & games.winning_team.eq(games[side+"_team"]))
        counted = goals.loc[goals.home.eq(side == "home")].groupby("game_id").size()
        rejected.update(games.index[score.ne(counted.reindex(games.index, fill_value=0))])
    regular = x[x.period.le(3) & ~gid.isin(rejected)]
    return regular.sort_values(["game_id", "period", "seconds", "event_id"]).reset_index(drop=True), sorted(rejected)


def following(x, attempt):
    """Map each event to a quick home (+1) or away (-1) attempt, or zero."""
    # Encode game/period gaps as >10 seconds so search never crosses a boundary.
    key = ((x.game_id.to_numpy(dtype=np.int64)*5 + x.period.to_numpy())*1300 + x.seconds.to_numpy())
    if (np.diff(key) < 0).any():
        raise ValueError("Unordered events")
    actions = attempt | x.event_type.eq("faceoff")
    target = pd.DataFrame(dict(key=key[actions], outcome=np.where(attempt[actions],
                                                               np.where(x.home[actions], 1, -1), 0)))
    grouped = target.groupby("key").outcome.agg(["min", "max"])
    result = grouped["min"].where(grouped["min"].eq(grouped["max"]), 0)
    times = np.r_[result.index.to_numpy(), np.iinfo(np.int64).max]
    idx = np.searchsorted(times, key, side="right")
    return np.where(times[idx] - key <= 10, np.r_[result.to_numpy(), 0][idx], 0)


def summarize(x):
    kind, zone = x.event_type, x.zone_code
    face, hit = kind.eq("faceoff"), kind.eq("hit")
    shot = kind.isin(["shot-on-goal", "goal", "missed-shot"])
    attempt = following(x, shot)
    won = attempt == np.where(x.home, 1, -1)
    lost = (attempt != 0) & ~won
    takeaway, giveaway = kind.eq("takeaway"), kind.eq("giveaway")
    minor = kind.eq("penalty") & x.duration.eq(2)
    counts = x.loc[minor, ["game_id", "period", "seconds", "home"]]
    both = counts.groupby(["game_id", "period", "seconds"]).home.transform("nunique").gt(1)
    minor.loc[both.index[both]] = False
    obstruction = x.desc_key.isin(["hooking", "holding", "interference", "tripping"])
    masks = {
        "faceoff_attack": face & zone.eq("O"), "faceoff_defense": face & zone.eq("D"),
        "faceoff_neutral": face & zone.eq("N"), "faceoff_created": face & won, "faceoff_lost": face & lost,
        "turnover_take": takeaway, "turnover_give": giveaway & zone.eq("D"),
        "turnover_created": takeaway & won, "turnover_allowed": giveaway & lost,
        "contact_attack": hit & zone.eq("O"), "contact_defense": hit & zone.eq("D"),
        "contact_block": kind.eq("blocked-shot"), "contact_created": hit & won, "contact_allowed": hit & lost,
        "discipline_minor": minor, "discipline_attack": minor & zone.eq("O"),
        "discipline_obstruction": minor & obstruction, "discipline_drawnAgainst": minor & x.drawn_by_player_id.notna(),
        "pressure_repeat": shot & won, "pressure_counter": shot & lost,
    }
    # Offensive draws include both those won and those lost by the attacking club.
    home = x.home.astype(int)
    data = pd.DataFrame(masks).groupby([x.game_id, home]).sum().unstack(fill_value=0)
    for side in (0, 1):
        starts = data["faceoff_attack", side] + data["faceoff_defense", 1-side]
        data["faceoff_starts", side] = starts
        data["pressure_starts", side] = starts
    return data


def boxes(root, games):
    path = checked(root/"research/pregame-prices/playbyplay.parquet", DIGEST)
    parts, skipped, count = [], [], 0
    for year, group in games.groupby("year"):
        raw = pd.read_parquet(path, columns=FIELDS, filters=[("season", "=", int(year*10000 + year+1))])
        x, rejected = audit(raw, group)
        skipped.extend(rejected)
        count += len(x)
        parts.append(summarize(x))
        print(year, len(x), rejected, flush=True)
    return pd.concat(parts, verify_integrity=True), dict(digest=DIGEST, skipped=skipped, events=count)


def run(root, dest):
    games = load(root)
    data, metadata = boxes(root, games)
    inputs, enough = histories(games, data, GROUPS)
    report(games, inputs, enough, metadata, dest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
