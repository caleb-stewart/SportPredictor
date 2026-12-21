"""Measure schedule distance and trip fatigue from pregame home market IDs."""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.nhl_forward_extension import KEYS, checked, read
from scripts.nhl_home_calibration import audit, TEAMS
from scripts.nhl_ice_time import evaluate
from scripts.nhl_opportunity_delay import EXPECTED

ARENAS = "386ea239b0cceea5381ba6b146b8f0f6a5361e2bde2f342e7b769eefdf34307a"
NAMES = {1:"Devils",2:"Islanders",3:"Rangers",4:"Flyers",5:"Penguins",6:"Bruins",7:"Sabres",
         8:"Canadiens",9:"Senators",10:"Leafs",12:"Hurricanes",13:"Panthers",14:"Lightning",
         15:"Capitals",16:"Blackhawks",17:"Wings",18:"Predators",19:"Blues",20:"Flames",
         21:"Avalanche",22:"Oilers",23:"Canucks",24:"Ducks",25:"Stars",26:"Kings",28:"Sharks",
         29:"Jackets",30:"Wild",52:"Jets",53:"Coyotes"}
BASES = ["likelihood","twelve","twelve_combined","half"]


def markets(path):
    source = read(path, ARENAS)
    cities = {name.split()[-1]:(item["lat"],item["long"]) for name,item in source.items()}
    if len(source) != len(cities) or set(cities) != set(NAMES.values()):
        raise ValueError("Unmatched home market")
    result = {i:cities[name] for i,name in NAMES.items()}
    result.update({54:(36.10278,-115.17833),55:(47.622,-122.354),
                   59:(40.76833,-111.90111),68:(40.76833,-111.90111)})
    return result


def leg(origin, dest):
    a, x, b, y = map(math.radians, (*origin, *dest))
    lat, lon = b-a, y-x
    hav = math.sin(lat/2)**2 + math.cos(a)*math.cos(b)*math.sin(lon/2)**2
    return 12742*math.asin(math.sqrt(hav)), 6371*lon*math.cos((a+b)/2), 6371*abs(lat)


def travel(team, venue, day, history, legs):
    prev, last_day, road, load, recent = history.get(team, (team, day-7, 0, np.zeros(2), []))
    gap = day-last_day
    if gap <= 0:
        raise ValueError("Repeated or reversed team date")
    km, east, north = legs[prev, venue]
    via = legs[prev,team][0]+legs[team,venue][0] if gap >= 4 else km
    movement = np.array([km, via])
    trips = [(d,x) for d,x in recent if day-d < 7] + [(day,movement)]
    load = .5**(gap/3)*load + movement
    away = team != venue
    streak = min(6, road+1) if away else 0
    current = np.array([km*(gap == 1), km*(gap == 2), km*(gap > 2), float(gap == 1 and km > 1000),
                        *sum(x for d,x in trips), *load,
                        streak, legs[team,venue][0], road*(not away), km*(not away),
                        max(0,east)/gap, max(0,-east)/gap, north/gap])
    history[team] = venue, day, streak, load, trips
    return current


def design(frame, locations):
    if (frame.index.has_duplicates or not frame.game_date.is_monotonic_increasing
            or not frame.year.is_monotonic_increasing or not frame[TEAMS].isin(list(locations)).all().all()):
        raise ValueError("Invalid fixtures")
    legs = {(a,b):leg(x,y) for a,x in locations.items() for b,y in locations.items()}
    ready = np.zeros(len(frame), bool)
    data = np.zeros((len(frame), 15))
    year = None
    for i, row in enumerate(frame.itertuples()):
        if row.year != year:
            history = {}
            year = row.year
        home, away = row.home_team_id, row.away_team_id
        date = row.game_date.toordinal()
        ready[i] = home in history and away in history
        data[i] = travel(home,home,date,history,legs)-travel(away,home,date,history,legs)
    return dict(direct=data[:,:4],load=data[:,4:8],trip=data[:,8:12],direction=data[:,12:],joint=data), ready


def run(root, dest):
    research = root/"research"
    locations = markets(research/"arena-input/teams.json")
    path = checked(research/"home-pp-01/predictions.csv.gz", EXPECTED)
    frame = pd.read_csv(path, index_col="game_id", parse_dates=["game_date"])
    inputs, ready = design(frame, locations)
    for key in BASES:
        result = evaluate(frame[KEYS].assign(likelihood=frame[key]), inputs, ready)
        frame = frame.join(result[list(inputs)].add_prefix(key+"_"), validate="one_to_one")
    report = audit(frame, BASES, list(inputs))
    report["eligible"] = int(ready.sum())
    dest.mkdir(exist_ok=False)
    frame.to_csv(dest/"predictions.csv.gz", compression={"method":"gzip","mtime":0})
    (dest/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
