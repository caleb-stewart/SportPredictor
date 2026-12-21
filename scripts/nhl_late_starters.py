"""Independent private comparison using goalie reports before scheduled NHL starts."""
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import sys

from scripts.nhl_consensus import IDENTITY, MODEL, aligned, save, stamp, start
from scripts.nhl_expanded_verify import DAILY
from scripts.nhl_live_scorecard import receipt
from scripts.nhl_opportunity_trial import RULE
from scripts.nhl_period_trial import confirmed
from scripts.nhl_refresh_trial import COEFFICIENT, digest, update

BEGIN = stamp("2026-12-21T23:00:00Z")
END = stamp("2027-07-01T00:00:00Z")
FOLDER = "nhl-starter-close"
VERSION = "starter-close-1"
METHODS = ("baseline","opportunity","goalie","joint")


def same(record, game):
    return (record["league"] == "nhl" and stamp(record["scheduled"]) == start(game)
            and all(record[k] == game[k] for k in IDENTITY))


def effects(daily, game, now):
    key = "nhl-"+str(game["game_id"])
    raw = (daily/"player-trial"/(key+".json")).read_bytes()
    match = (daily/"comparisons"/(key+".json")).read_bytes()
    player, comparison = json.loads(raw),json.loads(match)
    observed = stamp(player["roster_observed"])
    issued = stamp(player["issued"])
    if (player["version"]!="player-1" or comparison["version"]!="lineup-1"
            or any(not same(r,game) or r["model_sha256"]!=MODEL for r in (player,comparison))
            or not observed <= stamp(comparison["issued"]) <= issued <= now
            or issued-observed > dt.timedelta(minutes=10)
            or start(game)-observed > dt.timedelta(minutes=90)
            or comparison["roster_observed"] != player["roster_observed"]
            or comparison["input_hash"] != player["input_hash"]
            or not re.fullmatch("[0-9a-f]{64}",player["input_hash"])):
        raise ValueError("Unmatched or late roster")
    name = observed.astimezone(dt.UTC).strftime("%Y%m%dT%H%M%S%fZ.json")
    roster = (daily/"lineups"/key/name).read_bytes()
    observation = json.loads(roster)
    if (not same({"game_date":game["game_date"],**observation},game) or observation["observed"]!=player["roster_observed"]):
        raise ValueError("Different roster")
    for side in ("home","away"):
        active = [p["player"] for p in observation["roster"][side]
                  if not p["scratch"] and p["position"]=="G" and p["starter"]]
        team = comparison["teams"][side]
        if team["team"]!=game[side+"_team_id"] or active != [team["starter"]] or not active[0]:
            raise ValueError("Unconfirmed starting goalie")
    delta = COEFFICIENT*player["goalie_change"]
    probs = player["probabilities"]
    skater = .3*player["signals"]["attack"]+.03*player["signals"]["suppression"]
    if (probs["v4"]!=comparison["home_probability"]["original"]
            or not math.isclose(update(probs["v4"],delta),probs["calibrated_goalie"],abs_tol=1e-10,rel_tol=0)
            or not math.isclose(update(probs["v4"],skater+.5*player["signals"]["net"]),probs["roster"],
                                abs_tol=1e-10,rel_tol=0)):
        raise ValueError("Inconsistent player adjustment")
    return delta,skater,dict(player=digest(raw),lineup=digest(roster),comparison=digest(match),
                             observed=player["roster_observed"],issued=player["issued"])


def eligible(game,now):
    return (game["league_id"]==4 and BEGIN <= start(game) < END
            and 120 <= (start(game)-now).total_seconds() <= 600
            and not game["provider_final"] and not game["provider_pending_final"]
            and game["status"] in ("Scheduled","Pre-game")
            and all(game[k+"_goal_count"] is None for k in ("home","away")))


def create(daily,game,now):
    if not eligible(game,now):
        return None
    parent = daily/RULE.folder/f"pick-{game['game_id']}.json"
    original = receipt(daily,game)
    if original is None or not parent.exists():
        return None
    raw = parent.read_bytes()
    source = json.loads(raw)
    if (not aligned(source,game) or source["trial"]!=RULE.name or source["weights"]!=RULE.weights
            or not stamp(original["issued"]) <= stamp(source["issued"]) <= now
            or original["issued"]!=source["base_issued"]
            or original["probabilities"]["likelihood"]!=source["baseline"]):
        raise ValueError("Wrong opportunity prediction")
    try:
        delta,skater,proof = effects(daily,game,now)
    except (FileNotFoundError,KeyError,ValueError,TypeError,OverflowError,IndexError):
        if (start(game)-now).total_seconds()>240:
            return None
        delta,skater,proof = 0.,0.,None
    p = source["opportunity"]
    return {**{k:game[k] for k in (*IDENTITY,"scheduled_time_utc")},"trial":VERSION,
            "parent":digest(raw),"parent_route":source["route"],"baseline":source["baseline"],
            "opportunity":p,"goalie":update(p,delta),"joint":update(p,delta+skater),
            "player_evidence":proof,"evaluated":now.isoformat(),"issued":now.isoformat()}


def fixtures(raw):
    rows = json.loads(raw)
    if (not rows or len({g["game_id"] for g in rows})!=len(rows)
            or any(g["league_id"]!=4 or g["game_id"]//10000!=202602 for g in rows)):
        raise ValueError("Invalid NHL schedule")
    return [g for g in rows if g["scheduled_time_utc"] and BEGIN <= start(g) < END]


def due(daily,now):
    # Read two small archived packets locally before opening a database connection.
    if now>=END:
        return False
    for date in (now.date(),now.date()-dt.timedelta(days=1)):
        packet = daily/RULE.folder/f"inputs-{date}.json"
        if not packet.exists():
            continue
        for g in json.loads(packet.read_bytes())["games"].values():
            if (BEGIN<=start(g)<END and 120 <= (start(g)-now).total_seconds() <= 600
                    and not (daily/FOLDER/f"pick-{g['game_id']}.json").exists()):
                return True
    return False


def issue(daily, raw, clock):
    folder = daily/FOLDER
    folder.mkdir(exist_ok=True)
    for game in fixtures(raw):
        path = folder/f"pick-{game['game_id']}.json"
        if path.exists():
            continue
        record = create(daily,game,clock())
        if record:
            snapshot = folder/(digest(raw)+".json")
            if not snapshot.exists():
                save(snapshot,dict(rows=raw.decode()))
            issued = clock()
            if eligible(game,issued):
                save(path,dict(record,issued=issued.isoformat(),schedule=digest(raw)))
                print("Saved pregame record",game["game_id"],bool(record["player_evidence"]))


def grade(rows, picks):
    wins = dict.fromkeys(METHODS,0)
    brier = dict.fromkeys(METHODS,0.)
    missing,pending,unchanged = [],[],[]
    count = fixed = lost = 0
    for g in rows:
        gid = g["game_id"]
        if not confirmed(g):
            if g["provider_final"] or g["provider_pending_final"]:
                pending.append(gid)
            continue
        count += 1
        pick = picks.get(gid)
        if (not pick or not g["scheduled_time_utc"] or start(pick)!=start(g)
                or any(pick[k]!=g[k] for k in IDENTITY) or pick["trial"]!=VERSION
                or not 120 <= (start(g)-stamp(pick["issued"])).total_seconds() <= 600):
            missing.append(gid)
            continue
        won = g["home_goal_count"] > g["away_goal_count"]
        if not pick["player_evidence"]:
            unchanged.append(gid)
        for k in METHODS:
            p = pick[k]
            if not 0 < p < 1:
                raise ValueError("Invalid probability")
            wins[k] += int((p>=.5)==won)
            brier[k] += (p-won)**2
        different = (pick["goalie"]>=.5)!=(pick["opportunity"]>=.5)
        fixed += int(different and (pick["goalie"]>=.5)==won)
        lost += int(different and (pick["goalie"]>=.5)!=won)
    paired = count-len(missing)
    return dict(finals=count,covered=paired,confirmed_starters=paired-len(unchanged),no_update=unchanged,
                missing=missing,pending=pending,wins=wins,goalie_fixed=fixed,goalie_lost=lost,
                accuracy={k:v/count for k,v in wins.items()} if count else {},
                brier={k:v/paired for k,v in brier.items()} if paired else {})


if __name__ == "__main__":
    os.umask(0o077)
    root = Path.home()/".local/share/sportpredictor/v4"
    def now():
        return dt.datetime.now(dt.UTC)
    if "--due" in sys.argv:
        sys.exit(0 if due(root/DAILY,now()) else 3)
    issue(root/DAILY,sys.stdin.buffer.read(),now)
