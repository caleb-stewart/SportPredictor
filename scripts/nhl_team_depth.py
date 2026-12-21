"""Evaluate distributed ice time and production before each NHL game."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.nhl_forward_extension import KEYS, checked, read
from scripts.nhl_home_calibration import TEAMS, audit
from scripts.nhl_ice_time import evaluate
from scripts.nhl_scoring_process import schedule
from scripts.nhl_travel_distance import BASES

RELEASE = "dcd8076eca7d565a250044c599168f850de2546d52b29157e402bba23639fac4"
FIELDS = ["game_id", "game_date", "home_away", "team_id", "team_abbrev", "player_id",
          "position", "toi", "goals", "assists", "shots_on_goal"]
STATS = ["shots_on_goal", "assists", "seconds", "points"]
NON_VOLUME = [0, 1, 2, 5, 6, 7, 8, 9]


def skaters(root):
    frame, games, _ = schedule(root)
    folder = root/"research/depth-input"
    assets = {r["name"]:r for r in read(folder/"release.json", RELEASE)["assets"]}
    records = []
    for season in range(2016, 2028):
        key = f"player_box_{season}.parquet"
        path = checked(folder/key, assets[key]["digest"].removeprefix("sha256:"))
        data = pd.read_parquet(path, columns=FIELDS)
        boxes = data[(data.game_id//10000 % 100 == 2) & data.position.notna()]
        if set(boxes.game_id) != set(frame.index[frame.year.eq(season-1)]):
            raise ValueError("Incomplete season")
        records.append(boxes)
    x = pd.concat(records, ignore_index=True)
    if (x.isna().any().any() or x.duplicated(["game_id", "player_id"]).any()
            or not x.home_away.isin(["home", "away"]).all()
            or not x.position.isin(["C", "D", "L", "R"]).all()
            or not x.game_date.eq(x.game_id.map(games.game_date.dt.strftime("%Y-%m-%d"))).all()
            or not x.toi.str.fullmatch(r"\d+:[0-5]\d").all()):
        raise ValueError("Invalid player record")
    clock = x.toi.str.split(":", expand=True).astype(int)
    x["seconds"] = clock[0]*60+clock[1]
    x["points"] = x.goals+x.assists
    if (x[STATS+["goals"]].lt(0).any().any()
            or x.seconds.gt(3900).any()):
        raise ValueError("Impossible skater totals")
    sides = []
    for side in ("home", "away"):
        y = x[x.home_away.eq(side)].copy()
        if (not y.team_id.eq(y.game_id.map(frame[side+"_team_id"])).all()
                or not y.team_abbrev.eq(y.game_id.map(games[side+"_team"])).all()):
            raise ValueError("Club mismatch")
        shootout = games.period_ending.eq("SO") & frame.home_win.eq(int(side == "home"))
        target = games[side+"_score"]-shootout.astype(int)
        grouped = y.groupby("game_id")
        valid = (grouped.goals.sum().eq(target) & y.goals.le(y.shots_on_goal).groupby(y.game_id).all() & grouped.seconds.sum().between(14500, 20100)
                 & grouped.size().between(15, 18) & grouped.shots_on_goal.sum().gt(0))
        y = y[y.game_id.isin(valid.index[valid])].sort_values(["game_id", "seconds", "player_id"])
        sides.append(y)
        print(side, "rejected", int((~valid).sum()), flush=True)
    return frame, games, sides


def load(root):
    frame, _, sides = skaters(root)
    tables = []
    for y in sides:
        # Partition by roster size to avoid creating artificial skaters with zero minutes.
        blocks = []
        for n, block in y.groupby(y.groupby("game_id").game_id.transform("size")):
            values = block[STATS].to_numpy(float).reshape(-1, n, len(STATS))
            blocks.append(pd.DataFrame(measures(values), index=block.game_id.unique()))
        tables.append(pd.concat(blocks, verify_integrity=True).reindex(frame.index).to_numpy())
    return frame, np.stack(tables, axis=1)


def measures(values):
    """Rows are teams, skaters ordered by increasing minutes, then box quantities."""
    n = values.shape[1]
    totals = values.sum(axis=1)
    shares = values/np.maximum(totals[:, None], 1)
    weight = (2*np.arange(n)+1-n)/n
    breadth = 1-(np.sort(shares[:, :, :3], axis=1)*weight[None, :, None]).sum(axis=1)
    breadth[totals[:, :3] == 0] = 0.
    # Estimate concentration using distinct events so the same shot cannot
    # pair with itself. Under independent allocation by ice share the
    # expected concentration is the sum of squared ice shares.
    count = totals[:, :2]
    pairs = values[:, :, :2]
    same = (pairs*(pairs-1)).sum(axis=1)/np.maximum(count*(count-1), 1)
    adjusted = np.where(count >= 2, (shares[:, :, 2]**2).sum(axis=1)[:, None]-same, 0.)
    bottom = shares[:, :9].sum(axis=1)[:, [2, 0, 3]]
    return np.column_stack([breadth, count, adjusted, bottom])


def design(frame, boxes, window):
    if (not frame.game_date.is_monotonic_increasing or frame.index.has_duplicates
            or frame[TEAMS].isna().any().any()):
        raise ValueError("Expected complete chronological schedule")
    order = frame[TEAMS].to_numpy().ravel()
    dates = frame.game_date.repeat(2).reset_index(drop=True)
    seasons = frame.year.repeat(2).to_numpy()
    table = pd.DataFrame(boxes.reshape(len(order), -1))
    prior = pd.DataFrame(np.nan, index=table.index, columns=table.columns)
    rest = dates.groupby(order).diff().dt.days
    if rest.le(0).any():
        raise ValueError("Multiple games per club and date")
    for ix in table.groupby([seasons, order], sort=False).indices.values():
        valid = table.iloc[ix].dropna()
        # Forward-fill the rolling average and then lag by one scheduled game.
        past = valid.rolling(window).mean().reindex(ix).ffill().shift()
        prior.iloc[ix] = past.to_numpy()
    ready = prior.notna().all(axis=1).to_numpy().reshape(-1, 2).all(axis=1)
    a = prior.fillna(0).to_numpy()
    diff = a[::2]-a[1::2]
    tired = a[:, NON_VOLUME]*rest.eq(1).to_numpy()[:, None]
    inputs = dict(breadth=diff[:, :3], shot_volume=diff[:, 3:5], both=diff[:, :5],
                  adjusted=diff[:, 5:7], bottom=diff[:, 7:], all=diff, fatigue=tired[::2]-tired[1::2])
    return inputs, ready


def run(root, dest):
    frame, boxes = load(root)
    short, ready = design(frame, boxes, 10)
    long, enough = design(frame, boxes, 25)
    for key in BASES:
        start = frame[KEYS].assign(likelihood=frame[key])
        fitted = evaluate(start, short, ready)
        fitted = evaluate(fitted, {"long":long["all"]}, enough)
        methods = [*short, "long"]
        frame = frame.join(fitted[methods].add_prefix(key+"_"), validate="one_to_one")
    frame["ready10"], frame["ready25"] = ready, enough
    report = audit(frame, BASES, methods)
    dest.mkdir(exist_ok=False)
    frame.to_csv(dest/"predictions.csv.gz", compression={"method":"gzip", "mtime":0})
    (dest/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
