"""Measure the prospective NHL rule against backed-up pregame receipts."""
import datetime as dt
import json
import math
import os
from pathlib import Path
import random
import sys

from scripts.nhl_consensus import aligned, save
from scripts.nhl_expanded_verify import verify, DAILY
from scripts.nhl_opportunity_trial import RULE
from scripts.nhl_period_trial import confirmed
from scripts.nhl_refresh_trial import digest

EXPECTED = frozenset(range(2026020585, 2026021345))


def wilson_lower(wins, n):
    z = 1.959963984540054
    p = wins/n
    return (p + z*z/(2*n) - z*math.sqrt((p*(1-p)+z*z/(4*n))/n))/(1+z*z/n)


def progress(wins, finals):
    total = len(EXPECTED)
    point = math.ceil(62*total/100)
    conservative = next(k for k in range(point, total+1) if wilson_lower(k, total) >= .62)
    remaining = total-finals

    def target(required):
        needed = max(0, required-wins)
        return dict(required=required, still_needed=needed, possible=needed <= remaining,
                    fraction_of_remaining=needed/remaining if remaining else None)

    return dict(point=target(point), wilson=target(conservative))


def intervals(weekly):
    if len(weekly) < 8:
        return None
    blocks = [weekly[k] for k in sorted(weekly)]
    rng = random.Random(42)
    rates, gains = [], []
    for _ in range(10000):
        n, wins, baseline = map(sum, zip(*rng.choices(blocks, k=len(blocks))))
        rates.append(wins/n)
        gains.append((wins-baseline)/n)
    def bounds(values):
        values.sort()
        return [values[249], values[9750]]
    return dict(accuracy=bounds(rates), gain=bounds(gains))


def grade(rows, picks):
    seen, pending, missing, fallback, invalid = set(), [], [], [], []
    awaiting, displaced = [], []
    wins = dict.fromkeys(RULE.methods, 0)
    brier = dict.fromkeys(RULE.methods, 0.)
    weekly = {}
    finals = full = full_correct = fixed = lost = 0
    for game in rows:
        gid = game["game_id"]
        if game["game_date"] < RULE.first_date:
            continue
        if game["league_id"] != 4 or gid not in EXPECTED or gid in seen:
            raise ValueError("Unexpected or duplicate NHL fixture")
        seen.add(gid)
        pick = picks.get(gid)
        if pick and (not game["scheduled_time_utc"] or not aligned(pick, game)):
            displaced.append(gid)
            pick = None
        if pick and (pick["trial"] != RULE.name or pick["weights"] != RULE.weights):
            raise ValueError("Wrong model")
        if not confirmed(game):
            if pick:
                awaiting.append(gid)
            if game["provider_final"] or game["provider_pending_final"]:
                pending.append(gid)
            continue
        finals += 1
        week = dt.date.fromisoformat(game["game_date"]).isocalendar()[:2]
        group = weekly.setdefault(week, [0, 0, 0])
        group[0] += 1
        if not pick:
            missing.append(gid)
            continue
        won = game["home_goal_count"] > game["away_goal_count"]
        for k in RULE.methods:
            p = pick[k]
            if not 0 < p < 1:
                raise ValueError("Invalid probability")
            wins[k] += int((p >= .5) == won)
            brier[k] += (p-won)**2
        hit = (pick["opportunity"] >= .5) == won
        base = (pick["baseline"] >= .5) == won
        group[1] += int(hit)
        group[2] += int(base)
        if pick["route"] in ("split","unanimous"):
            full += 1
            full_correct += int(hit)
            fixed += int(hit and not base)
            lost += int(base and not hit)
        elif pick["route"] in ("fallback_base","fallback_nine"):
            fallback.append(gid)
        else:
            invalid.append(gid)
    paired = finals-len(missing)
    ci = intervals(weekly)
    lower = wilson_lower(wins["opportunity"], finals) if finals else None
    complete = finals == len(EXPECTED) and not invalid
    passed = bool(complete and ci and ci["accuracy"][0] >= .62 and lower >= .62
                  and ci["gain"][0] > 0 and brier["opportunity"] <= brier["baseline"]
                  and fixed > lost and 100*full_correct >= 62*full)
    targets = progress(wins["opportunity"], finals)
    evidence = dict(backed_up=len(picks), graded=paired, awaiting_final=sorted(awaiting),
                    misaligned=sorted(displaced))
    return dict(evidence=evidence, targets=targets, expected=len(EXPECTED), scheduled=len(seen), finals=finals, remaining=len(EXPECTED)-finals,
                verified_receipts=paired, missing=missing, pending=pending, fallback=fallback, invalid=invalid,
                orphaned_picks=sorted(set(picks)-seen), wins=wins, weeks=len(weekly), weekly_95=ci, wilson_low=lower,
                accuracy={k:v/finals for k,v in wins.items()} if finals else {},
                paired_brier={k:v/paired for k,v in brier.items()} if paired else {},
                full=dict(games=full, correct=full_correct, fixed=fixed, lost=lost),
                wins_still_needed=targets["point"]["still_needed"],
                complete=complete, meets_review_criteria=passed)


def review(root, raw):
    manifest = max((root/"backups").glob("????????T??????Z.sha256"))
    text = manifest.read_text()
    verify(root, text, RULE)
    folder = DAILY/RULE.folder
    picks = {}
    for line in text.splitlines():
        checksum, name = line.split("  ", 1)
        path = Path(name)
        if path.parent == folder and path.name.startswith("pick-"):
            data = (root/path).read_bytes()
            if digest(data) != checksum:
                raise ValueError("Changed receipt")
            p = json.loads(data)
            picks[p["game_id"]] = p
    rows = json.loads(raw)
    if not rows:
        raise ValueError("Empty schedule")
    result = grade(rows, picks)
    dest = root/"research/opportunity/review"
    dest.mkdir(parents=True, exist_ok=True)
    report = dict(result, manifest=manifest.name, manifest_sha256=digest(text.encode()), schedule=digest(raw),
                  asof=dt.datetime.now(dt.UTC).isoformat())
    snapshot = dest/(digest(raw)+".json")
    if not snapshot.exists():
        save(snapshot, dict(rows=raw.decode()))
    if digest(json.loads(snapshot.read_bytes())["rows"].encode()) != report["schedule"]:
        raise ValueError("Archived schedule changed")
    save(dest/(manifest.stem+"-"+digest(json.dumps(report, sort_keys=True).encode())+".json"), report)
    save(dest/"latest.json", report, True)
    print("NHL opportunity review", result["evidence"], result["finals"], "finals", result["full"],
          "missing", result["missing"], "targets", result["targets"])


if __name__ == "__main__":
    os.umask(0o077)
    review(Path.home()/".local/share/sportpredictor/v4", sys.stdin.buffer.read())
