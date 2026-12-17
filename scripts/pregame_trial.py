"""Private prospective player, close-game and confidence evaluation."""

import datetime as dt
import gzip
import hashlib
import json
from collections import defaultdict

import pandas as pd

from scripts.development_trial import evaluate_pairs
from scripts.paired_forecast import issue_paired
from scripts.player_trial import earlier_boxes
from scripts.shadow_hockey_v4 import upcoming
from services.pregame_models import close, confidence, plans, predict, tier
from services.pregame_strength import projections

SPEC = {
    "nhl": "d7ef131df5785a13c5ea1a0c70d2c51bd8d36a211c20a000c3a66452ea354b7d",
    "whl": "1a33f117371fb758d74a1039d09ce60116d0320a7f9b3db0bb2457b921f6e559",
}


def matches(daily, snapshot, targets, rows):
    """Ignore changes to other clubs. Require identical fixture and prior club results."""
    if not isinstance(snapshot, str) or len(snapshot) != 64 or set(snapshot) - set("0123456789abcdef"):
        return []
    raw = gzip.decompress((daily / "schedules" / f"{snapshot}.json.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest() != snapshot:
        raise ValueError("Invalid original schedule")
    original = json.loads(raw)
    allowed = []
    for g in targets:
        clubs = {g["home_team_id"], g["away_team_id"]}

        def relevant(data, game=g, teams=clubs):
            return sorted(
                [
                    r
                    for r in data
                    if r["league_id"] == game["league_id"]
                    and (
                        r["game_id"] == game["game_id"]
                        or (
                            r["game_date"] < game["game_date"]
                            and teams.intersection((r["home_team_id"], r["away_team_id"]))
                        )
                    )
                ],
                key=lambda r: r["game_id"],
            )

        if g in original and relevant(original) == relevant(rows):
            allowed.append(g)
    return allowed


def issue(daily, dest, model_dir, folder, spec, day, rows, history, schedule):
    league = spec["league"]
    now = dt.datetime.now(dt.UTC)
    groups = defaultdict(list)
    for g in rows:
        if g["game_date"] != str(day) or g["league_id"] != {"nhl": 4, "whl": 1}[league]:
            continue
        name = f"{league}-{g['game_id']}.json"
        if (folder / name).exists() or not (dest / name).exists():
            continue
        original = json.loads((dest / name).read_bytes())
        if (
            original.get("features")
            and original.get("snapshot")
            and dt.datetime.fromisoformat(original["scheduled"]) > now
        ):
            groups[original["snapshot"]].append(g)
    evidence = {"current_schedule": schedule}

    def features(games, fixtures):
        past = games[games.year >= 2025]
        boxes, digest = earlier_boxes(daily, league, set(past.game_id), dt.datetime.now(dt.UTC))
        evidence.update(box_digest=digest, boxes=len(boxes))
        return projections(past, boxes, league, fixtures)

    def forecast(base, extra, spec, p):
        values = predict(p, base | extra, spec["models"])
        bands = {k: tier(v) for k, v in {"v4": p, **values}.items()}
        return values, {**evidence, "tiers": bands, "close": close(p)}

    skipped = 0
    for snapshot, targets in groups.items():
        valid = matches(daily, snapshot, targets, rows)
        if not valid:
            skipped += len(targets)
            continue
        skipped += len(targets) - len(valid)
        fixtures = upcoming(valid, league, now, day - dt.timedelta(days=1))
        if not fixtures.empty:
            issue_paired(
                folder,
                dest,
                model_dir,
                history,
                fixtures,
                spec,
                snapshot,
                digest=SPEC[league],
                features=features,
                forecast=forecast,
            )
    return skipped


def analysis(pairs, methods):
    frame = pd.DataFrame([{"home_win": r["home_win"], **r["probabilities"]} for r in pairs])
    near = frame[close(frame.v4)]
    return {
        "confidence": {k: confidence(frame, k) for k in ["v4", *methods]},
        "close_games": len(near),
        "close_correct": {k: int(near[k].ge(0.5).eq(near.home_win).sum()) for k in ["v4", *methods]},
    }


def run(daily, dest, model_dir, league, day, rows, history, missing, schedule):
    path = daily / "pregame-study" / f"{league}-spec.json"
    if not path.exists():
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPEC[league]:
        raise ValueError("Unverified player model")
    spec = json.loads(raw)
    if spec["league"] != league or set(spec["models"]) != set(plans(league)):
        raise ValueError("Unexpected model family")
    folder = daily / "pregame-trial"
    skipped = 0
    if not missing and spec["through"] < str(day) < "2027-07-01":
        skipped = issue(daily, dest, model_dir, folder, spec, day, rows, history, schedule)
    stats = evaluate_pairs(folder, dest, league, rows, SPEC[league], list(spec["models"]), analysis=analysis)
    stats.update(schedule_mismatch=skipped, deferred_history=bool(missing))
    return stats
