"""Archive verified discipline features when the primary event archive lags."""
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError

import numpy as np
import pandas as pd

from scripts import nhl_possession as events
from scripts.nhl_consensus import delay,save
from scripts.nhl_expanded_feeds import download
from scripts.nhl_forward_extension import checked

TAG = "nhl_pbp_lite"
NAME = "play_by_play_lite_2027.parquet"
INFO = "https://api.github.com/repos/sportsdataverse/sportsdataverse-data/releases/tags/"+TAG
URL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"+TAG+"/"+NAME
COLUMNS = ("game_id event_type event_id period period_time event_team_abbr event_team_type secondary_type "
           "x_fixed penalty_minutes event_player_2_id game_date season season_type home_abbr away_abbr "
           "home_score away_score").split()
METRICS = ["discipline_minor","discipline_attack","discipline_obstruction","discipline_drawnAgainst"]
KEYS = pd.MultiIndex.from_product([METRICS,[0,1]],names=[None,"home"])
FIELDS = [f"{k}_{side}" for k,side in KEYS]


def convert(raw):
    """Keep only eight team counts after verifying both identities and the final."""
    frame = pd.read_parquet(io.BytesIO(raw), columns=COLUMNS)
    frame = frame[frame.season_type.eq("R")].copy()
    if (frame.empty or not frame.season.eq("20262027").all()
            or not (frame.game_id//10000 == 202602).all() or frame.duplicated(["game_id","event_id"]).any()):
        raise ValueError("Invalid season or duplicated events")
    final = frame[frame.event_type.eq("GAME_END")].set_index("game_id",verify_integrity=True)
    shootout = final.index[final.period.eq(5)]
    final = final[["game_date","home_abbr","away_abbr","home_score","away_score"]].copy()
    attempts = frame[frame.period.eq(5) & frame.event_type.eq("GOAL")]
    tally = attempts.groupby(["game_id","event_team_type"]).size().unstack(fill_value=0)
    tally = tally.reindex(index=shootout,columns=["home","away"],fill_value=0)
    reliable = tally.home.ne(tally.away) & final.loc[shootout,"home_score"].eq(final.loc[shootout,"away_score"])
    final = final.drop(index=shootout[~reliable])
    for side,other in (("home","away"),("away","home")):
        winners = shootout[reliable & tally[side].gt(tally[other])]
        final.loc[winners,side+"_score"] += 1
    if final.empty:
        raise ValueError("No verified final games")
    x = frame[frame.game_id.isin(final.index) & frame.event_type.isin(["PENALTY","GOAL","FACEOFF"])
              & frame.period.between(1,4)].copy()
    if not x.event_team_type.isin(["home","away"]).all():
        raise ValueError("Unresolved event owner")
    for field in ["game_date","home_abbr","away_abbr"]:
        if not x[field].eq(x.game_id.map(final[field])).all():
            raise ValueError("Fixture changed within game")
    home = x.event_team_type.eq("home")
    if not x.event_team_abbr.eq(x.home_abbr.where(home,x.away_abbr)).all():
        raise ValueError("Wrong event team")
    x["home"] = home
    x["seconds"] = x.period_time.str[:2].astype(int)*60 + x.period_time.str[3:].astype(int)
    if not x.period_time.str.fullmatch("[01][0-9]:[0-5][0-9]|20:00").all():
        raise ValueError("Invalid clock")
    x["event_type"] = x.event_type.str.lower()
    x["duration"] = x.penalty_minutes
    x["desc_key"] = x.secondary_type
    x["drawn_by_player_id"] = x.event_player_2_id
    x["zone_code"] = np.where(x.x_fixed.where(home,-x.x_fixed) >= 25, "O", "")
    penalties = x.event_type.eq("penalty")
    incomplete = penalties & (x.duration.isna() | (x.duration.eq(2) & (x.x_fixed.isna() | x.desc_key.isna())))
    final = final.drop(index=x.game_id[incomplete].unique())
    # Reject truncated feeds even if they contain a final scoreboard row.
    for side in ("home","away"):
        goals = x[x.event_type.eq("goal") & x.event_team_type.eq(side)].groupby("game_id").size()
        expected = final[side+"_score"] - (final.index.isin(shootout) &
                    final[side+"_score"].gt(final["away_score" if side=="home" else "home_score"])).astype(int)
        final = final[expected.eq(goals.reindex(final.index,fill_value=0))]
    regular = x[x.period.le(3)].sort_values(["game_id","period","seconds","event_id"])
    counts = events.summarize(regular).loc[:,KEYS].copy()
    counts.columns = FIELDS
    return final.join(counts,how="inner").sort_index()


def matched(data,games):
    if data.index.has_duplicates or games.index.has_duplicates:
        raise ValueError("Ambiguous schedule")
    data = data.loc[data.index.intersection(games.index)]
    target = games.loc[data.index]
    ok = data.game_date.eq(target.game_date.dt.strftime("%Y-%m-%d"))
    for side in ("home","away"):
        ok &= data[side+"_abbr"].eq(target[side+"_team"]) & data[side+"_score"].eq(target[side+"_score"])
    counts = data.loc[ok,FIELDS].copy()
    counts.columns = KEYS
    if not np.isfinite(counts.to_numpy()).all() or (counts < 0).any().any():
        raise ValueError("Invalid event counts")
    for metric in METRICS[1:]:
        if (counts[metric] > counts[METRICS[0]]).any().any():
            raise ValueError("Inconsistent penalty totals")
    return counts


def supplement(history,data,games):
    # Always use the primary archive for overlap. A conflict disables the
    # supplementary batch rather than silently changing a historical feature.
    counts = matched(data,games)
    overlap = history.index.intersection(counts.index)
    if not len(overlap) or not np.array_equal(history.loc[overlap,KEYS].values,counts.loc[overlap].values):
        raise ValueError("Discipline sources disagree")
    extra = counts.drop(index=overlap)
    return pd.concat([history.loc[:,KEYS],extra],verify_integrity=True)


def archive(folder,day,manifest,raw):
    asset, = [r for r in manifest["assets"] if r["name"]==NAME]
    sha = hashlib.sha256(raw).hexdigest()
    if (asset["browser_download_url"] != URL or len(raw)!=asset["size"] or asset["digest"]!="sha256:"+sha):
        raise ValueError("Unexpected schedule data source")
    table = convert(raw)
    if table.empty or table.game_date.max() >= day:
        raise ValueError("No eligible past archive")
    payload = table.to_parquet(index=True)
    digest = hashlib.sha256(payload).hexdigest()
    target = folder/(digest+".parquet")
    if not target.exists():
        temp = target.with_suffix(".part")
        temp.write_bytes(payload)
        temp.replace(target)
    checked(target,digest)
    save(folder/(day+".json"),dict(source=URL,raw_sha256=sha,digest=digest,file=target.name,
                                  retrieved=dt.datetime.now(dt.UTC).isoformat(),games=len(table),
                                  through=str(table.game_date.max())))
    print("Discipline archive",len(table),table.game_date.max())


def missing_primary(root, day):
    """Request another archive only if verified games have no primary events."""
    rows = json.loads((root/"slates"/(day+".json")).read_bytes())
    required = {r["game_id"] for r in rows if "2026-12-18" < r["game_date"] < day
                and r["provider_final"] and not r["provider_pending_final"] and r["verified_stats"]}
    sources = sorted((root/"events").glob("????-??-??.json"))
    if required and sources:
        meta = json.loads(sources[-1].read_bytes())
        path = checked(root/"events"/meta["file"],meta["digest"])
        required.difference_update(pd.read_parquet(path,columns=["game_id"]).game_id)
    return required


def refresh(folder,day):
    folder.mkdir(exist_ok=True,parents=True)
    state = folder/"state.json"
    previous = json.loads(state.read_bytes()) if state.exists() else {}
    if ((folder/(day+".json")).exists() or previous.get("attempt")==day
            or previous.get("until",0)>time.time() or day >= "2027-07-01"):
        return
    save(state,dict(attempt=day),True)
    try:
        meta = json.loads(download(INFO))
        item, = [r for r in meta["assets"] if r["name"]==NAME]
        if item["browser_download_url"]!=URL or not 0 < item["size"] < 70_000_000:
            raise ValueError("Invalid asset")
        prior = sorted(folder.glob("????-??-??.json"))
        if prior and "sha256:"+json.loads(prior[-1].read_bytes())["raw_sha256"]==item["digest"]:
            return
        time.sleep(1)
        archive(folder,day,meta,download(URL))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        now = time.time()
        status = exc.code if isinstance(exc,HTTPError) else None
        save(state,dict(attempt=day,until=now+max(3600,delay(exc,now)),error=type(exc).__name__,status=status),True)
        print("Discipline archive unavailable",status,type(exc).__name__)


if __name__ == "__main__":
    os.umask(0o077)
    root = Path.home()/".local/share/sportpredictor/v4/research/expanded"
    day = str(dt.datetime.now(dt.UTC).date())
    if missing_primary(root,day):
        refresh(root/"discipline",day)
