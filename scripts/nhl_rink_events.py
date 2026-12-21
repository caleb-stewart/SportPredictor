"""Compare previous NHL event rates before and after allowing for rink effects."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import nhl_home_opportunities as pp
from scripts.nhl_forward_extension import KEYS, checked, read
from scripts.nhl_home_calibration import audit, TEAMS, SLATE
from scripts.nhl_ice_time import evaluate
from scripts.nhl_opportunity_delay import EXPECTED
from scripts.nhl_shot_context import ALIASES
from scripts.nhl_travel_distance import BASES

RELEASE = "bfd23431f7fe6b671a6e04020a5469380c56592e7ef4246958bfef8d356eb3dc"
EVENTS = ["hits","takeaways","giveaways","dZoneGiveaways","shotsOnGoal","missedShots",
          "blockedShotAttempts","rebounds","freeze","playContinuedInZone","playContinuedOutsideZone"]
PRIOR = np.array([15,5,7,4,22,10,11,1.4,5,13,12])
FIELDS = ["game_date","home_team","away_team","home_score","away_score"]


def venues(folder, games):
    assets = {r["name"]:r for r in read(folder/"release.json", RELEASE)["assets"]}
    parts = []
    for year in range(2016,2028):
        name = f"game_info_{year}.parquet"
        data = pd.read_parquet(checked(folder/name,assets[name]["digest"].removeprefix("sha256:")))
        regular = data[data.game_type.eq("R")].copy()
        if (not regular.season.eq((year-1)*10001+1).all() or not regular.game_state.eq("OFF").all()
                or regular.venue.isna().any()):
            raise ValueError("Invalid venue history")
        parts.append(regular)
    archived = pd.concat(parts).set_index("game_id",verify_integrity=True)
    archived["game_date"] = pd.to_datetime(archived.game_date)
    archived = archived.rename(columns={"home_team_abbr":"home_team","away_team_abbr":"away_team"})
    pd.testing.assert_frame_equal(archived[FIELDS].sort_index(),games.loc[archived.index,FIELDS].sort_index(),
                                  check_dtype=False)
    return archived.venue.to_dict()


def boxes(path, games):
    source = games.rename(columns={"home_score":"home_goal_count","away_score":"away_goal_count"})
    valid = pp.power.shot_quality(path,source.reset_index())
    columns = [k+s for k in EVENTS for s in ("For","Against")]
    raw = pd.read_csv(path,usecols=["gameId","home_or_away","situation","team","iceTime",*columns])
    raw = raw[raw.gameId.isin(valid) & raw.situation.eq("5on5")]
    sides = []
    for side in ("home","away"):
        rows = raw[raw.home_or_away.eq(side.upper())].set_index("gameId",verify_integrity=True).loc[list(valid)]
        if not rows.team.replace(ALIASES).eq(games.loc[rows.index,side+"_team"]).all():
            raise ValueError("Wrong team for event totals")
        sides.append(rows)
    home,away = sides
    if not home.iceTime.eq(away.iceTime).all():
        raise ValueError("Unpaired exposure")
    values = np.stack([r[columns].to_numpy(float).reshape(len(r),len(EVENTS),2) for r in sides],axis=1)
    if not np.isfinite(values).all() or (values<0).any():
        raise ValueError("Invalid event counts")
    np.testing.assert_array_equal(values[:,0],values[:,1,:,::-1])
    return {gid:(seconds/3000,obs) for gid,seconds,obs in zip(home.index,home.iceTime,values[:,:,:,0],strict=True)
            if 1200 <= seconds <= 3900}


def load(root):
    folder = root/"research"
    frame = pd.read_csv(checked(folder/"home-pp-01/predictions.csv.gz",EXPECTED),
                        index_col="game_id",parse_dates=["game_date"])
    prior = pp.power.sources(root)[FIELDS]
    slate = read(folder/"expanded/slates/2026-12-21.json",SLATE)
    recent = pd.DataFrame([g for g in slate if "2026-12-19" <= g["game_date"] <= "2026-12-20"])
    recent["game_date"] = pd.to_datetime(recent.game_date)
    recent = recent.rename(columns={s+field:s+dest for s in ("home","away")
                                    for field,dest in [("_code","_team"),("_goal_count","_score")]})
    games = pd.concat([prior,recent.set_index("game_id")[FIELDS]],verify_integrity=True)
    pd.testing.assert_series_equal(games.game_date,frame.game_date)
    if not (games.home_score > games.away_score).eq(frame.home_win).all():
        raise ValueError("Changed final score")
    arenas = venues(folder/"game-info",games)
    early = prior.game_date.le(str(pp.power.FREEZE))
    history = {}
    for path,sha,group in [(root/"snapshots/2026-12-14/moneypuck.csv.gz",pp.power.ORIGINAL,prior[early]),
                           (folder/"extension-01/teams.csv.gz",pp.power.TEAMS,prior[~early]),
                           (root/"daily/20261214/situations-2026-12-20.csv.gz",pp.TEAMS_FILE,games.loc[recent.game_id])]:
        history.update(boxes(checked(path,sha),group))
    return frame,arenas,history


def design(frame,arenas,history):
    if (frame.index.has_duplicates or not frame.game_date.is_monotonic_increasing
            or not frame.year.is_monotonic_increasing or frame[TEAMS].isna().any().any()):
        raise ValueError("Expected ordered games")
    # Axes are model (ordinary or adjusted), offense or defense, event.
    teams = defaultdict(lambda:np.zeros((2,2,len(EVENTS))))
    rinks = defaultdict(lambda:np.zeros(len(EVENTS)))
    seen = defaultdict(int)
    prior = np.tile(PRIOR,(2,2,1))
    intercept = np.log(prior)
    ids = frame[TEAMS].to_numpy()
    ready = np.zeros(len(frame),bool)
    x = np.zeros((len(frame),2,len(EVENTS)))
    year = None
    for ix in frame.groupby("game_date",sort=False).indices.values():
        if year != frame.year.iloc[ix[0]]:
            year = frame.year.iloc[ix[0]]
            for v in teams.values():
                v *= .5
            for v in rinks.values():
                v *= .75
        if np.unique(ids[ix]).size != 2*len(ix):
            raise ValueError("Repeated team date")
        league = intercept.mean(axis=1)
        for i in ix:
            h,a = ids[i]
            x[i] = (np.exp(league+teams[h][:,0]+teams[a][:,1])
                    -np.exp(league+teams[a][:,0]+teams[h][:,1]))
            ready[i] = min(seen[h],seen[a]) >= 5
        for i in ix:
            gid = frame.index[i]
            if gid not in history or gid not in arenas:
                continue
            h,a = ids[i]
            venue = rinks[arenas[gid]]
            exposure,counts = history[gid]
            expected = intercept + teams[h] + teams[a][:,::-1]
            expected[1] += venue
            residual = (counts - exposure*np.exp(expected))/np.maximum(prior*exposure,1)
            intercept += .002*residual
            teams[h] = .99*teams[h]+.025*residual
            teams[a] = .99*teams[a]+.025*residual[:,::-1]
            venue += .02*residual[1].mean(axis=0)
            seen[h] += 1
            seen[a] += 1
    return dict(ordinary=x[:,0],possession=x[:,1,:4],shots=x[:,1,4:7],loose=x[:,1,7:],
                corrected=x[:,1],difference=x[:,1]-x[:,0]),ready


def run(root,dest):
    frame,arenas,history = load(root)
    inputs,ready = design(frame,arenas,history)
    for key in BASES:
        out = evaluate(frame[KEYS].assign(likelihood=frame[key]),inputs,ready)
        frame = frame.join(out[list(inputs)].add_prefix(key+"_"),validate="one_to_one")
    report = audit(frame,BASES,list(inputs))
    report.update(venues=len(arenas),boxes=len(history),used=len(set(history)&set(arenas)),ready=int(ready.sum()))
    dest.mkdir(exist_ok=False)
    frame.to_csv(dest/"predictions.csv.gz",compression={"method":"gzip","mtime":0})
    (dest/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("dest",type=Path)
    args = parser.parse_args()
    run(args.root,args.dest)
