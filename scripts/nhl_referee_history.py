"""Learn team penalty rates while accounting for the officials of past games."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

from scripts import nhl_home_opportunities as pp
from scripts.nhl_forward_extension import KEYS, checked, read
from scripts.nhl_home_calibration import audit
from scripts.nhl_ice_time import evaluate
from scripts.nhl_opportunity_delay import EXPECTED
from scripts.train_hockey_v4 import scores
from services import nhl_penalty_ratings as penalty

RELEASE = "20c3cce9dc415eedc476c8ddde15d4aecccde68010d138181c1778564e8c22cb"
METHODS = ["shared","types","sides"]


def pairs(data, frame):
    refs = data[data.role.eq("referee") & data.game_id.isin(frame.index)].copy()
    if (refs.game_date.ne(refs.game_id.map(frame.game_date.dt.strftime("%Y-%m-%d"))).any()
            or refs.season.ne(10001*refs.game_id.map(frame.year)+1).any()):
        raise ValueError("Officials do not match season and date")
    refs["name"] = refs.name.str.strip()
    bad = refs.name.isna() | refs.name.eq("") | refs.duplicated(["game_date","name"],keep=False)
    grouped = refs[~refs.game_id.isin(refs.game_id[bad])].groupby("game_id").name.agg(tuple)
    return {k:v for k,v in grouped.items() if len(v)==2}


def assignments(folder, frame):
    assets = {x["name"]:x for x in read(folder/"release.json", RELEASE)["assets"]}
    data = []
    for year in sorted(frame.year.unique()):
        name = f"officials_{year+1}.parquet"
        digest = assets[name]["digest"].removeprefix("sha256:")
        rows = pd.read_parquet(checked(folder/name,digest))
        if not rows.season.eq(10001*year+1).all():
            raise ValueError("Invalid official season")
        data.append(rows)
    return pairs(pd.concat(data, ignore_index=True),frame)


class History:
    def __init__(self, crews, method):
        self.crews = crews
        self.method = method
        self.values = defaultdict(lambda:np.zeros((2,4)))
        self.year = None
        self.errors = {}

    def __call__(self, state, gid, clubs, observed, pregame):
        if state["year"] != self.year:
            for v in self.values.values():
                v *= .75
            self.year = state["year"]
        counts = np.array([[n,b,c,n-b-c] for n,b,c in observed])
        self.errors[gid] = ((counts[:,0]-pregame[:,0])**2).mean()
        if gid not in self.crews or self.method == "original":
            penalty.advance(state, *clubs, observed)
            return
        refs = [self.values[key] for key in self.crews[gid]]
        # Offset the expected counts only while updating this completed game.
        offset = refs[0]+refs[1]
        league = np.asarray(state["league"])
        state["league"] = (league+offset).tolist()
        penalty.advance(state, *clubs, observed)
        residual = (np.asarray(state["league"])-league-offset)/.002
        state["league"] = (np.asarray(state["league"])-offset).tolist()
        if self.method == "shared":
            residual = residual[:,0].sum()
        elif self.method == "types":
            residual = residual.sum(axis=0)
        elif self.method != "sides":
            raise ValueError("Unknown crew adjustment")
        for v in refs:
            v *= .99
            v += .005*residual


def run(root, dest):
    frame, boxes, calls = pp.load(root)
    folder = root/"research"
    crews = assignments(folder/"officials",frame)
    path = checked(folder/"home-pp-01/predictions.csv.gz",EXPECTED)
    original = pd.read_csv(path,index_col="game_id")
    pd.testing.assert_index_equal(frame.index,original.index)
    frame["opportunity"] = original.twelve_combined
    errors = {}
    for method in ["original",*METHODS]:
        history = History(crews,method)
        volume, advantage, projection, ready = pp.design(frame,boxes,calls,after_game=history)
        errors[method] = pd.Series(history.errors)
        favorite = volume[:, :1]*logit(frame.twelve.to_numpy())[:,None]
        x = np.column_stack([volume,advantage,favorite,projection])
        result = evaluate(frame[KEYS].assign(likelihood=frame.twelve),{"model":x},ready)
        if method == "original":
            np.testing.assert_allclose(result.model,frame.opportunity,rtol=0,atol=1e-10)
        else:
            frame["opportunity_"+method] = result.model
    report = audit(frame,["opportunity"],METHODS)
    report.update(crews=len(crews),used=len(set(calls)&set(crews)))
    losses = pd.DataFrame(errors)
    for label,lo,hi in (("screen",2018,2021),("check",2022,2024),("recent",2025,2026),
                        ("2025",2025,2025),("2026",2026,2026)):
        group = frame[frame.year.between(lo,hi)]
        metric = losses.loc[losses.index.intersection(group.index)]
        report[label].update(twelve=scores(group,["twelve"])["twelve"],matches=len(metric),
                             penalty_mse=metric.mean().to_dict())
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
