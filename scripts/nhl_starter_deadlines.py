"""Audit timely goalie identities and simulate two pregame deadlines on the same games."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path

import pandas as pd

from scripts import nhl_late_starters as late
from scripts.nhl_forward_extension import checked, read
from scripts.nhl_home_calibration import SLATE
from scripts.nhl_opportunity_delay import EXPECTED
from scripts.train_hockey_v4 import scores

BACKUP = "20261221T191048Z.sha256"
SHA = "d0dbc08bbcbbabb2a00070a5f68390ba76764a6eba5d41ca425199ad8db6312d"
BASES = ("likelihood","twelve_combined")


def adjustment(root, manifest, game, minutes):
    key = f"nhl-{game['game_id']}"
    path = late.DAILY/"player-trial"/(key+".json")
    if path not in manifest:
        return 0.,0.,None
    player = read(root/path,manifest[path])
    now = late.start(game)-dt.timedelta(minutes=minutes)
    if player["goalie_change"] is None or late.stamp(player["issued"])>now:
        return 0.,0.,None
    goalie,skater,proof = late.effects(root/late.DAILY,game,now)
    observed = late.stamp(proof["observed"]).astimezone(dt.UTC)
    comparison = late.DAILY/"comparisons"/path.name
    roster = late.DAILY/"lineups"/key/observed.strftime("%Y%m%dT%H%M%S%fZ.json")
    for source, field in ((path,"player"),(comparison,"comparison"),(roster,"lineup")):
        if manifest[source]!=proof[field]:
            raise ValueError("Unverified starter record")
    teams = read(root/comparison,manifest[comparison])["teams"]
    return goalie,skater,{side:teams[side]["starter"] for side in ("home","away")}


def identify(root,manifest,games,starters):
    matched = checked_sides = 0
    for game in games:
        gid = game["game_id"]
        if gid not in starters:
            continue
        path = late.DAILY/"players"/"nhl"/f"{gid}.json"
        if path not in manifest:
            continue
        box = read(root/path,manifest[path])
        if (box["league"]!="nhl" or box["game_id"]!=gid or box["game_date"]!=game["game_date"]
                or late.stamp(box["retrieved"]) <= late.start(game)):
            raise ValueError("Wrong final box")
        for side in ("home","away"):
            if box[side]["id"]!=game[side+"_team_id"]:
                raise ValueError("Wrong team")
            ids = [p["id"] for p in box[side]["goalies"] if p["starter"]]
            if len(ids)==1:
                matched += int(ids[0]==starters[gid][side])
                checked_sides += 1
    return dict(reports=2*len(starters),checked=checked_sides,matched=matched)


def simulate(frame,changes):
    out = frame.copy()
    for key in BASES:
        for label,delta in (("goalie",changes[:,0]),("joint",changes.sum(axis=1))):
            out[key+"_"+label] = [late.update(p,v) for p,v in zip(frame[key],delta,strict=True)]
    return out


def run(root,dest):
    folder = root/"research"
    text = checked(root/"backups"/BACKUP,SHA).read_text()
    manifest = {Path(path):sha for sha,path in (line.split("  ",1) for line in text.splitlines())}
    data = pd.read_csv(checked(folder/"home-pp-01/predictions.csv.gz",EXPECTED),index_col="game_id")
    slate = read(folder/"expanded/slates/2026-12-21.json",SLATE)
    games = [g for g in slate if "2026-12-15"<=g["game_date"]<"2026-12-21"]
    if len(games)!=49 or len({g["game_id"] for g in games})!=49:
        raise ValueError("Incomplete December cohort")
    for game in games:
        row = data.loc[game["game_id"]]
        if (not late.confirmed(game) or any(game[k]!=row[k] for k in late.IDENTITY[1:])
                or row.home_win != (game["home_goal_count"]>game["away_goal_count"])):
            raise ValueError("Changed final")
    frame = data.loc[[g["game_id"] for g in games],["game_date","home_win",*BASES]]
    report = {}
    entries = []
    for minutes in (10,3):
        inputs = {g["game_id"]:adjustment(root,manifest,g,minutes) for g in games}
        starters = {gid:v[2] for gid,v in inputs.items() if v[2] is not None}
        shifts = pd.DataFrame([v[:2] for v in inputs.values()]).to_numpy()
        estimates = simulate(frame,shifts)
        estimates["available"] = estimates.index.isin(starters)
        estimates["minutes"] = minutes
        entries.append(estimates)
        results = {}
        for key in BASES:
            methods = [key,key+"_goalie",key+"_joint"]
            stats = scores(estimates,methods)
            base = estimates[key].ge(.5).eq(estimates.home_win)
            for method in methods[1:]:
                hit = estimates[method].ge(.5).eq(estimates.home_win)
                stats[method].update(fixed=int((~base&hit).sum()),lost=int((base&~hit).sum()))
            results[key] = stats
        identity = identify(root,manifest,games,starters)
        report[minutes] = dict(scores=results,covered=len(starters),identity=identity)
        print(minutes,len(starters),identity,{k:[v["correct"] for v in a.values()] for k,a in results.items()})
    dest.mkdir(exist_ok=False)
    pd.concat(entries).to_csv(dest/"predictions.csv.gz",compression={"method":"gzip","mtime":0})
    (dest/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("dest",type=Path)
    args = parser.parse_args()
    run(args.root,args.dest)
