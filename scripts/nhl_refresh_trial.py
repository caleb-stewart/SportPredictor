"""Compare first NHL forecasts with updates computed shortly before puck drop."""
import datetime as dt
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from scripts.nhl_consensus import END, IDENTITY, MODEL, SPEC, VERSION, aligned, save, stamp, start
from scripts.nhl_live_scorecard import receipt
from scripts.nhl_period_trial import confirmed

BEGIN = stamp("2026-12-20T13:00:00Z")
METHODS = ("first", "refresh", "goalie", "joint")
TRIAL = "nhl-refresh-1"
COEFFICIENT = 0.23831850228015383  # player_trial.NHL_COEFFICIENT, verified in tests


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def snapshot(daily, now):
    info = json.loads((daily/"latest.json").read_bytes())
    if not 0 <= (now-stamp(info["asof"])).total_seconds() <= 1800:
        raise ValueError("Stale forecast snapshot")
    raw = gzip.decompress((daily/"schedules"/(info["schedule"]+".json.gz")).read_bytes())
    if digest(raw) != info["schedule"]:
        raise ValueError("Schedule digest changed")
    rows = [r for r in json.loads(raw) if r["league_id"] == 4]
    if not rows or len({r["game_id"] for r in rows}) != len(rows):
        raise ValueError("Empty or ambiguous NHL schedule")
    return rows, info["schedule"]


def update(p, delta):
    if not 0 < p < 1 or not math.isfinite(delta):
        raise ValueError("Invalid pregame adjustment")
    return 1/(1+math.exp(-delta)*(1-p)/p) if delta else p


def adjustment(daily, row, first, now):
    path = daily/"player-trial"/f"nhl-{row['game_id']}.json"
    try:
        raw = path.read_bytes()
        trial = json.loads(raw)
        trial["scheduled_time_utc"] = trial["scheduled"]
        if (trial["version"] != "player-1" or trial["league"] != "nhl" or trial["model_sha256"] != MODEL
                or not aligned(trial, row) or not stamp(trial["roster_observed"]) <= stamp(trial["issued"]) <= now
                or (stamp(trial["issued"])-stamp(trial["roster_observed"])).total_seconds() > 600
                or abs(trial["probabilities"]["v4"]-first["probabilities"]["v4"]) > 1e-10):
            return None
        delta = COEFFICIENT * trial["goalie_change"]
        if not math.isclose(update(trial["probabilities"]["v4"], delta),
                            trial["probabilities"]["calibrated_goalie"], rel_tol=0, abs_tol=1e-10):
            return None
        return dict(digest=digest(raw), shift=delta, issued=trial["issued"], observed=trial["roster_observed"])
    except (FileNotFoundError, ValueError, TypeError, KeyError, OverflowError):
        return None


def pending(daily, row, now):
    left = (start(row)-now).total_seconds()
    if (not 600 <= left <= 3600 or start(row) < BEGIN or row["game_date"] >= END
            or row["provider_final"] or row["provider_pending_final"]
            or any(row[s+"_goal_count"] is not None for s in ("home", "away"))):
        return None
    first = receipt(daily, row)
    if first is None or stamp(first["issued"]) > now:
        return None
    player = adjustment(daily, row, first, now)
    if player is None and left > 1200:
        return None
    return first, player


def record(row, first, player, forecast, issued, schedule):
    if (start(row)-issued).total_seconds() < 600:
        return None
    p = first["probabilities"]["likelihood"]
    fresh = forecast["probability"] if forecast else p
    shift = player["shift"] if player else 0.
    if (forecast and forecast["through"] >= row["game_date"]) or stamp(first["issued"]) > issued:
        raise ValueError("Feature date or receipt after cutoff")
    return dict(**{k: row[k] for k in (*IDENTITY, "scheduled_time_utc")}, trial=TRIAL, spec=SPEC, model=MODEL,
                base_version=VERSION, first=p, refresh=fresh, goalie=update(p, shift), joint=update(fresh, shift),
                first_issued=first["issued"], first_schedule=first["snapshot"], first_through=first["features_through"],
                goalie_input=player, refreshed_input=forecast, schedule=schedule, issued=issued.isoformat())


def optional(daily):
    return {str(p.relative_to(daily)): digest(p.read_bytes())
            for p in [*daily.glob("quality-*.json"), *(daily/"nhl").glob("*.json")]}


def compute(root, daily, rows, targets, now, source):
    from scripts.preview_hockey import eligible, estimates
    from scripts.v4_daily import prior_results
    from scripts.export_final_replays import FREEZE

    if digest(source) != SPEC:
        raise ValueError("Wrong online specification")
    spec = json.loads(source)
    inputs = optional(daily)
    forecasts, gaps = {}, {}
    for day, fixtures in eligible(rows, "nhl", now):
        group = fixtures[fixtures.game_id.isin(targets)]
        if group.empty:
            continue
        history, missing = prior_results(rows, "nhl", FREEZE, day)
        if missing:
            gaps[str(day)] = missing
            continue
        outputs, weights, through = estimates(root, daily, rows, "nhl", day, group, spec)
        if "likelihood" not in outputs:
            raise ValueError("No refreshed V4.1 forecast")
        for gid in group.game_id:
            forecasts[gid] = dict(probability=float(outputs.at[gid, "likelihood"]), weights=weights,
                                  components=outputs.loc[gid].to_dict(), through=through,
                                  optional=inputs, finals=len(history))
    if inputs != optional(daily):
        raise ValueError("Optional data changed during refresh")
    return forecasts, gaps


def grade(dest, cohort):
    records = [r for r in cohort if confirmed(r)]
    hits, changes, brier = (dict.fromkeys(METHODS, 0) for _ in range(3))
    missing, no_update, no_goalie = [], [], []
    for row in records:
        gid = row["game_id"]
        path = dest/f"pick-{gid}.json"
        pick = json.loads(path.read_bytes()) if path.exists() else None
        if not pick or pick["trial"] != TRIAL or pick["spec"] != SPEC or not aligned(pick, row):
            missing.append(gid)
            continue
        if not pick["refreshed_input"]:
            no_update.append(gid)
        if not pick["goalie_input"]:
            no_goalie.append(gid)
        won = row["home_goal_count"] > row["away_goal_count"]
        for name in METHODS:
            p = pick[name]
            if not 0 < p < 1:
                raise ValueError("Invalid probability in receipt")
            hits[name] += int((p >= .5) == won)
            changes[name] += int((p >= .5) != (pick["first"] >= .5))
            brier[name] += (p-won)**2
    n = len(records)
    paired = n-len(missing)
    return dict(finals=n, paired=paired, missing=missing, no_refresh=no_update, no_goalie=no_goalie,
                correct=hits, changed=changes, accuracy={k:v/n for k,v in hits.items()} if n else {},
                brier={k:v/paired for k,v in brier.items()} if paired else {})


def run(root, dest, source, probe=False):
    daily = root/"daily/20261214"
    now = dt.datetime.now(dt.UTC)
    rows, schedule = snapshot(daily, now)
    cohort = [r for r in rows if r["scheduled_time_utc"] and start(r) >= BEGIN and r["game_date"] < END]
    if probe:
        targets = [r["game_id"] for r in cohort if now < start(r) <= now+dt.timedelta(hours=24)]
        refreshed, gaps = compute(root, daily, rows, targets, now, source)
        print("Read-only check", len(refreshed), "recomputed", len(targets), "scheduled", gaps)
        return
    todo, gaps = {}, {}
    for row in cohort:
        gid = row["game_id"]
        if not (dest/f"pick-{gid}.json").exists():
            inputs = pending(daily, row, now)
            if inputs:
                todo[gid] = (row, *inputs)
    if todo:
        forecasts, gaps = compute(root, daily, rows, list(todo), now, source)
        for gid, args in todo.items():
            issued = dt.datetime.now(dt.UTC)
            if gid not in forecasts and (start(args[0])-issued).total_seconds() > 1200:
                continue
            pick = record(*args, forecasts.get(gid), issued, schedule)
            if pick:
                save(dest/f"pick-{gid}.json", pick)
    result = grade(dest, cohort)
    result.update(asof=now.isoformat(), receipts=len(list(dest.glob("pick-*.json"))),
                  schedule=schedule, gaps=gaps, scheduled=len(cohort))
    save(dest/"latest.json", result, True)
    print(result)


if __name__ == "__main__":
    os.umask(0o077)
    run(Path("/data"), Path("/evidence"), Path("nhl-spec.json").read_bytes(), "--probe" in sys.argv)
