"""Timestamp V4.1 and two nine-model forecasts together, before puck drop."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys

from scripts.nhl_consensus import END, IDENTITY, VERSION, aligned, save, stamp, start
from scripts.nhl_live_scorecard import receipt
from scripts.nhl_penalty_trial import DIGEST as PENALTY
from scripts.nhl_period_trial import DIGEST as REGULATION, confirmed
from services.nhl_combination import NAMES, estimate, pooled

DIGEST = "8acd85564da5798ca5ce7fa1081764e91510a167360af0a40164c7637c22f098"
ELO = "3cf08a7ab0960c8ff422cfcf1101f79d4771d3d0f16631a4731e048d225bddcb"
BEGIN = stamp("2026-12-20T03:00:00Z")
METHODS = ("baseline", "pooled", "full")
ALIGNED_FROM = "2026-12-21"
ALIGNED_FOLDER = "nhl-aligned-elo"


def history(spec, rows, target):
    past = {int(team): [(stamp(t), rink, overtime) for t, rink, overtime in dates]
            for team, dates in spec["history"].items()}
    seen = set()
    for row in sorted(rows, key=lambda g: g["game_date"]):
        day = row["game_date"]
        if not spec["through"] < day < target["game_date"] or not confirmed(row):
            continue
        if row["ending"] not in ("REG", "OT", "SO"):
            raise ValueError("Missing final period")
        for team in (row["home_team_id"], row["away_team_id"]):
            if (team, day) in seen:
                raise ValueError("Ambiguous prior date")
            seen.add((team, day))
            past.setdefault(team, []).append((start(row), row["home_team_id"], row["ending"] != "REG"))
    return past


def inputs(daily, game, base, now):
    key = game["game_id"]
    values = {k: base["probabilities"][k] for k in NAMES[:5]}
    hashes = {}
    exact = game["game_date"] >= ALIGNED_FROM
    for label, folder, digest, field in [
        ("elo", ALIGNED_FOLDER if exact else "elo-trial", ELO, None), ("single", "nhl-period-trial", REGULATION, "single"),
        ("joint", "nhl-penalty-trial", PENALTY, "penalty")
    ]:
        name = f"pick-{key}.json" if field else f"nhl-{key}.json"
        raw = (daily/folder/name).read_bytes()
        row = json.loads(raw)
        if not field:
            row["scheduled_time_utc"] = row["scheduled"]
            if exact and (row["schedule"] != base["snapshot"] or row["base_issued"] != base["issued"]
                          or row["features_through"] != base["features_through"]
                          or stamp(row["issued"]) < stamp(base["issued"])
                          or row["base_spec"] != base["spec"] or row["reference"] != base["probabilities"]):
                raise ValueError("Mismatched original forecast")
            if (row["spec"] != digest or row["league"] != "nhl" or row["model_sha256"] != base["model"]
                    or abs(row["probabilities"]["v4"]-values["v4"]) > 1e-10):
                raise ValueError("Mismatched Elo reference")
            values.update({k: row["probabilities"][k] for k in NAMES[5:7]})
        else:
            if (row["digest"] != digest or row["base_version"] != VERSION
                    or row["baseline"] != values["likelihood"] or row["base_issued"] != base["issued"]):
                raise ValueError("Mismatched secondary reference")
            values[label] = row[field]
        if not aligned(row, game) or stamp(row["issued"]) > now or row["features_through"] >= game["game_date"]:
            raise ValueError("Unmatched game or late input")
        hashes[label] = hashlib.sha256(raw).hexdigest()
    return values, hashes


def create(daily, game, spec, rows, now):
    remaining = (start(game)-now).total_seconds()
    if (not 600 <= remaining <= 4200 or start(game) < BEGIN or game["provider_final"]
            or game["provider_pending_final"] or game["status"] not in ("Scheduled", "Pre-game")
            or not spec["through"] < game["game_date"] < END
            or any(game[k+"_goal_count"] is not None for k in ("home", "away"))):
        return None
    base = receipt(daily, game)
    if base is None or stamp(base["issued"]) > now:
        return None
    p = base["probabilities"]["likelihood"]
    try:
        values, hashes = inputs(daily, game, base, now)
        mean = pooled(values, spec)
        adjusted, route = estimate(values, spec, game["home_team_id"], game["away_team_id"],
                                   start(game), history(spec, rows, game))
    except (FileNotFoundError, TypeError, ValueError, KeyError) as exc:
        if remaining > 1200:
            return None
        mean = adjusted = p
        values, hashes, route = {}, {}, "fallback_" + type(exc).__name__
    return {**{k:game[k] for k in (*IDENTITY, "scheduled_time_utc")},
            "baseline":p, "base_version":VERSION, "base_issued":base["issued"], "pooled":mean, "full":adjusted,
            "inputs":values, "digests":hashes, "digest":DIGEST, "route":route, "issued":now.isoformat()}


def grade(folder, rows):
    correct = dict.fromkeys(METHODS, 0)
    brier = dict.fromkeys(METHODS, 0.)
    changes = dict.fromkeys(METHODS, 0)
    missing, fallback = [], []
    n = 0
    for row in rows:
        if not confirmed(row):
            continue
        n += 1
        path = folder/f"pick-{row['game_id']}.json"
        record = json.loads(path.read_bytes()) if path.exists() else None
        if not record or record["digest"] != DIGEST or not aligned(record, row):
            missing.append(row["game_id"])
            continue
        if record["route"].startswith("fallback"):
            fallback.append(row["game_id"])
        won = row["home_goal_count"] > row["away_goal_count"]
        for method in METHODS:
            p = record[method]
            correct[method] += int((p >= .5) == won)
            changes[method] += int((p >= .5) != (record["baseline"] >= .5))
            brier[method] += (p-won)**2
    paired = n-len(missing)
    return dict(finals=n, paired=paired, missing=missing, fallback=fallback, correct=correct, changed=changes,
                accuracy={k:v/n for k,v in correct.items()} if n else {},
                brier={k:v/paired for k,v in brier.items()} if paired else {})


def run(daily, raw, source):
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError("Changed combination specification")
    spec = json.loads(source)
    rows = json.loads(raw)
    if (not rows or any(g["league_id"] != 4 or not spec["through"] < g["game_date"] < END for g in rows)
            or len({g["game_id"] for g in rows}) != len(rows) or tuple(spec["names"]) != NAMES):
        raise ValueError("Invalid input schedule or model")
    folder = daily/"nhl-combination-trial"
    folder.mkdir(exist_ok=True)
    cohort = [r for r in rows if r["scheduled_time_utc"] and start(r) >= BEGIN]
    digest = hashlib.sha256(raw).hexdigest()
    for game in cohort:
        path = folder/f"pick-{game['game_id']}.json"
        if path.exists():
            continue
        pick = create(daily, game, spec, rows, dt.datetime.now(dt.UTC))
        if pick:
            issued = dt.datetime.now(dt.UTC)
            if (start(game)-issued).total_seconds() < 600:
                continue
            snapshot = folder/(digest+".json")
            if not snapshot.exists():
                save(snapshot, {"rows":raw.decode()})
            save(path, {**pick, "schedule":digest, "issued":issued.isoformat()})
    result = grade(folder, cohort)
    result.update(asof=dt.datetime.now(dt.UTC).isoformat(), scheduled=len(cohort),
                  receipts=len(list(folder.glob("pick-*.json"))))
    save(folder/"latest.json", result, True)
    print(result)


if __name__ == "__main__":
    os.umask(0o077)
    run(Path.home()/".local/share/sportpredictor/v4/daily/20261214", sys.stdin.buffer.read(),
        Path("combination.json").read_bytes())
