"""Private prospective evaluation of the frozen regulation-feature winner model."""
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from scripts.nhl_consensus import BEGIN, END, IDENTITY, MODEL, SPEC, VERSION, aligned, save, stamp, start

DIGEST = "d192896d99dcac1568776851d6953b24d936aaacd4f40fbddd9cd39ec0cdb970"
MODEL_ID = "regulation-single-1"


def logistic(value):
    return 1 / (1 + math.exp(-value))


def predict(spec, game, base):
    if not 0 < base < 1:
        raise ValueError("Invalid V4.1 reference")
    h, a = [spec["state"][str(game[s + "_team_id"])] for s in ("home", "away")]
    x = [math.log(base / (1 - base))] + [h[i] - a[i] for i in (0, 1, 2, 3, 4, 5)]
    return logistic(spec["constant"] + sum(v*w for v, w in zip(x, spec["weights"], strict=True)))


def confirmed(g):
    return (g["provider_final"] and not g["provider_pending_final"] and g["verified_stats"]
            and None not in (g["home_goal_count"], g["away_goal_count"])
            and g["home_goal_count"] != g["away_goal_count"])


def advance(spec, rows, target):
    through = spec["through"]
    if not through < target < END:
        raise ValueError("Wrong season or cutoff")
    seen = set()
    for row in sorted(rows, key=lambda r: r["game_date"]):
        day = row["game_date"]
        if not through < day < target or not confirmed(row):
            continue
        period = row["ending"]
        margin = row["home_goal_count"] - row["away_goal_count"]
        if period not in ("REG", "OT", "SO") or (period != "REG" and abs(margin) != 1):
            raise ValueError("Unverified final period")
        for team in (row["home_team_id"], row["away_team_id"]):
            if (day, team) in seen:
                raise ValueError("Ambiguous schedule")
            seen.add((day, team))
        h, a = [spec["state"][str(row[s + "_team_id"])] for s in ("home", "away")]
        won = int(margin > 0)
        extra = period != "REG"
        deltas = [.15 * ((.5 if extra else won) - logistic(.15 + h[0] - a[0])),
                  .035 * ((0 if extra else max(-4, min(4, margin))) - .24 - (h[1] - a[1])),
                  .12 * (period == "OT") * (won - logistic(h[2] - a[2])),
                  .12 * (period == "SO") * (won - logistic(h[3] - a[3]))]
        for i, value in enumerate(deltas):
            h[i] += value
            a[i] -= value
        for side in (h, a):
            side[4] += .04 * (extra - .23 - side[4])
            side[5] += .08 * extra * ((period == "SO") - .33 - side[5])
            side[6] += .04 * (row["home_goal_count"] + row["away_goal_count"] - extra - 5.7 - side[6])
        spec["through"] = day


def create(spec, game, record, now, digest, *, predictor=predict, model_id=MODEL_ID, spec_hash=DIGEST,
           method="single"):
    if (record["model"] != MODEL or record["spec"] != SPEC or record["league_id"] != 4
            or not aligned(record, game) or not record["features_through"] < game["game_date"]
            or not spec["through"] < game["game_date"] or stamp(record["issued"]) > now
            or not 600 <= (start(game) - now).total_seconds() <= 4200
            or game["provider_final"] or game["provider_pending_final"] or game["status"] not in ("Scheduled", "Pre-game")
            or any(game.get(k + "_goal_count") is not None for k in ("home", "away"))):
        return None
    base = record["probabilities"]["likelihood"]
    return {**{k: game[k] for k in (*IDENTITY, "scheduled_time_utc")}, "issued": now.isoformat(),
            "base_version": VERSION, "base_issued": record["issued"], "features_through": spec["through"],
            "candidate": model_id, "digest": spec_hash, "schedule": digest, "baseline": base,
            method: predictor(spec, game, base)}


def grade(folder, rows, *, method="single", spec_hash=DIGEST):
    total = changes = 0
    hits = {"baseline": 0, method: 0}
    brier = dict.fromkeys(hits, 0.)
    missing = []
    for g in rows:
        if not confirmed(g):
            continue
        total += 1
        path = folder / f"pick-{g['game_id']}.json"
        pick = json.loads(path.read_bytes()) if path.exists() else None
        if not pick or pick["digest"] != spec_hash or not aligned(pick, g):
            missing.append(g["game_id"])
            continue
        won = g["home_goal_count"] > g["away_goal_count"]
        changes += int((pick[method] >= .5) != (pick["baseline"] >= .5))
        for k in hits:
            hits[k] += int((pick[k] >= .5) == won)
            brier[k] += (pick[k] - won)**2
    n = total - len(missing)
    return dict(finals=total, paired=n, missing=missing, changed=changes, correct=hits,
                accuracy={k: v/total for k, v in hits.items()} if total else {},
                brier={k: v/n for k, v in brier.items()} if n else {})


def run(daily, raw, source, *, directory="nhl-period-trial", method="single", model_id=MODEL_ID,
        spec_hash=DIGEST, update=advance, predictor=predict):
    if hashlib.sha256(source).hexdigest() != spec_hash:
        raise ValueError("Changed specification")
    now = dt.datetime.now(dt.UTC)
    folder = daily / directory
    folder.mkdir(exist_ok=True)
    rows = json.loads(raw)
    if (not rows or any(g["league_id"] != 4 or not "2026-12-14" < g["game_date"] < END for g in rows)
            or len({g["game_id"] for g in rows}) != len(rows)):
        raise ValueError("Missing or ambiguous schedule")
    cohort = [g for g in rows if g["scheduled_time_utc"] and start(g) >= BEGIN]
    digest = hashlib.sha256(raw).hexdigest()
    for g in cohort:
        path = folder / f"pick-{g['game_id']}.json"
        record = daily / "online-picks" / f"nhl-{g['game_id']}.json"
        if path.exists() or not record.exists() or not 600 <= (start(g) - now).total_seconds() <= 4200:
            continue
        spec = json.loads(source)
        update(spec, rows, g["game_date"])
        pick = create(spec, g, json.loads(record.read_bytes()), dt.datetime.now(dt.UTC), digest,
                      predictor=predictor, model_id=model_id, spec_hash=spec_hash, method=method)
        if pick:
            snapshot = folder / (digest + ".json")
            if not snapshot.exists():
                save(snapshot, {"rows": raw.decode()})
            save(path, pick)
    report = grade(folder, cohort, method=method, spec_hash=spec_hash)
    report.update(asof=now.isoformat(), scheduled=len(cohort), receipts=len(list(folder.glob("pick-*.json"))))
    save(folder / "latest.json", report, True)
    print(report)


if __name__ == "__main__":
    os.umask(0o077)
    run(Path.home() / ".local/share/sportpredictor/v4/daily/20261214",
        sys.stdin.buffer.read(), Path("single.json").read_bytes())
