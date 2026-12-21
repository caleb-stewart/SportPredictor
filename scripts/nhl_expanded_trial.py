"""Issue immutable 14-model NHL forecasts alongside the nine-model trial."""
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Callable, NamedTuple

from scripts import nhl_combination_trial as nine
from scripts.nhl_consensus import END, IDENTITY, aligned, save, stamp, start
from scripts.nhl_live_scorecard import receipt
from scripts.nhl_period_trial import confirmed
from scripts.nhl_refresh_trial import BEGIN, digest, update
from scripts.nhl_verify_receipts import verify_pick

TRIAL = "expanded-1"
WEIGHTS = "9d3468e5bf5a63bd78d2733d29c1d8600bd856a40d99919beae4edbb59c4dccc"
METHODS = ("baseline", "nine", "reference", "half")


def predict(nine_pick, extra, mix):
    inputs = dict(nine_pick["inputs"])
    base = inputs["likelihood"]
    for key in ("replace_slow_win", "slow_credit"):
        inputs[key] = extra[key]
    for key in ("style", "weighted", "discipline"):
        inputs[key] = update(base, extra[key])
    if set(inputs) != set(mix["columns"]) or len(inputs) != 14 or len(mix["columns"]) != 14:
        raise ValueError("Unexpected candidates")
    values = [inputs[k] for k in mix["columns"]]
    if not all(type(v) in (int, float) and 0 < v < 1 for v in values):
        raise ValueError("Bad probability")
    if sum(p >= .5 for p in values) in (0, 14):
        if nine_pick["route"] != "unanimous":
            raise ValueError("Missing time adjustment")
        p, route = nine_pick["full"], "unanimous"
    else:
        weights = mix["weights"]["pooled"]["2026"]
        z = sum(w*math.log(v/(1-v)) for w, v in zip(weights, values, strict=True))
        p, route = update(.5, z), "split"
    return p, update(p, .5*(extra["quality"]+extra["overall"])), route


class Rule(NamedTuple):
    name: str
    weights: str
    methods: tuple[str, ...]
    folder: str
    sources: tuple[str, ...]
    predict: Callable
    first_date: str
    research: str
    weight_path: str


EXPANDED = Rule(TRIAL, WEIGHTS, METHODS, "nhl-expanded-trial", ("teams", "shots", "events"),
                predict, "2026-12-20", "expanded", "disagreement-01/metrics.json")


def supplement(packet, game, now, rule=EXPANDED):
    day = game["game_date"]
    item = packet["games"][str(game["game_id"])]
    if (packet["day"] != day or packet["through"] >= day or stamp(packet["issued"]) > now
            or not aligned(dict(item, issued=packet["issued"]), game)):
        raise ValueError("Late or mismatched supplement")
    for name in rule.sources:
        through = packet["coverage"][name]["through"]
        if (through > packet["through"] or
                (dt.date.fromisoformat(day)-dt.date.fromisoformat(through)).days > 3):
            raise ValueError("Stale or future source")
    return item["values"]


def create(daily, folder, game, spec, mix, now, rule=EXPANDED):
    remaining = (start(game)-now).total_seconds()
    if (game["game_date"] < rule.first_date or not 600 <= remaining <= 4200 or start(game) < BEGIN or game["provider_final"]
            or game["provider_pending_final"] or game["status"] not in ("Scheduled", "Pre-game")
            or any(game[k+"_goal_count"] is not None for k in ("home", "away"))):
        return None
    base = receipt(daily, game)
    if base is None or stamp(base["issued"]) > now:
        return None
    base_p = base["probabilities"]["likelihood"]
    old = daily/"nhl-combination-trial"
    evidence = {}
    route = "fallback_base"
    p = full = half = base_p
    try:
        raw = (old/f"pick-{game['game_id']}.json").read_bytes()
        pick = json.loads(raw)
        if (not aligned(pick, game) or stamp(pick["issued"]) > now or pick["baseline"] != base_p
                or not re.fullmatch("[0-9a-f]{64}", pick["schedule"])):
            raise ValueError("Wrong nine-member receipt")
        previous = json.loads((old/(pick["schedule"]+".json")).read_bytes())["rows"].encode()
        verify_pick(daily, spec, pick, previous)
        if pick["route"] not in ("split", "unanimous"):
            raise ValueError("Incomplete existing forecast")
        evidence["nine"] = digest(raw)
        p = half = full = pick["full"]
        route = "fallback_nine"
        packet = (folder/f"inputs-{game['game_date']}.json").read_bytes()
        extra = supplement(json.loads(packet), game, now, rule)
        p, half, route = rule.predict(pick, extra, mix)
        evidence["inputs"] = digest(packet)
    except (FileNotFoundError, KeyError, TypeError, ValueError, OverflowError) as exc:
        if remaining > 1080:
            return None
        evidence["reason"] = type(exc).__name__
    return {**{k:game[k] for k in (*IDENTITY, "scheduled_time_utc")}, "trial":rule.name, "weights":rule.weights,
            "baseline":base_p, "nine":full, rule.methods[2]:p, rule.methods[3]:half, "route":route,
            "issued":now.isoformat(), "base_issued":base["issued"], "evidence":evidence}


def grade(folder, cohort, rule=EXPANDED):
    hits, changed, brier = (dict.fromkeys(rule.methods, 0) for _ in range(3))
    missing, fallback, pending = [], [], []
    count = 0
    for game in cohort:
        gid = game["game_id"]
        if not confirmed(game):
            if game["provider_final"]:
                pending.append(gid)
            continue
        count += 1
        path = folder/f"pick-{gid}.json"
        pick = json.loads(path.read_bytes()) if path.exists() else None
        if not pick or pick["trial"] != rule.name or pick["weights"] != rule.weights or not aligned(pick, game):
            missing.append(gid)
            continue
        if pick["route"].startswith("fallback"):
            fallback.append(gid)
        won = game["home_goal_count"] > game["away_goal_count"]
        for key in rule.methods:
            p = pick[key]
            if not 0 < p < 1:
                raise ValueError("Invalid probability")
            hits[key] += int(won == (p >= .5))
            changed[key] += int((pick["baseline"] >= .5) != (p >= .5))
            brier[key] += (p-won)**2
    paired = count-len(missing)
    return dict(finals=count, paired=paired, correct=hits, changed=changed, missing=missing, pending=pending,
                fallback=fallback, accuracy={k:v/count for k,v in hits.items()} if count else {},
                brier={k:v/paired for k,v in brier.items()} if paired else {})


def run(daily, raw, source, weights, probe, rule=EXPANDED):
    if digest(source) != nine.DIGEST or digest(weights) != rule.weights:
        raise ValueError("Spec changed")
    spec, mix = json.loads(source), json.loads(weights)
    rows = json.loads(raw)
    if (not rows or any(r["league_id"] != 4 or not spec["through"] < r["game_date"] < END for r in rows)
            or len({r["game_id"] for r in rows}) != len(rows)):
        raise ValueError("Invalid schedule")
    folder = daily/rule.folder
    cohort = [g for g in rows if g["game_date"] >= rule.first_date and g["scheduled_time_utc"] and start(g) >= BEGIN]
    if probe:
        now = dt.datetime.now(dt.UTC)
        targets = [g for g in cohort if now < start(g) < now+dt.timedelta(hours=24)]
        for g in targets:
            packet = json.loads((folder/f"inputs-{g['game_date']}.json").read_bytes())
            supplement(packet, g, now, rule)
        print("Checked pregame inputs", len(targets))
        return
    folder.mkdir(exist_ok=True)
    for game in cohort:
        path = folder/f"pick-{game['game_id']}.json"
        if path.exists():
            continue
        pick = create(daily, folder, game, spec, mix, dt.datetime.now(dt.UTC), rule)
        if pick:
            snapshot = folder/(digest(raw)+".json")
            if not snapshot.exists():
                save(snapshot, {"rows": raw.decode()})
            issued = dt.datetime.now(dt.UTC)
            if (start(game)-issued).total_seconds() >= 600:
                save(path, dict(pick, schedule=digest(raw), issued=issued.isoformat()))
    result = grade(folder, cohort, rule)
    result.update(asof=dt.datetime.now(dt.UTC).isoformat(), scheduled=len(cohort),
                  receipts=len(list(folder.glob("pick-*.json"))))
    save(folder/"latest.json", result, True)
    print(result)


if __name__ == "__main__":
    os.umask(0o077)
    run(Path.home()/".local/share/sportpredictor/v4/daily/20261214", sys.stdin.buffer.read(),
        Path("combination.json").read_bytes(), Path("metrics.json").read_bytes(), "--probe" in sys.argv)
