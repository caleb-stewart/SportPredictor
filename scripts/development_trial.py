"""Append private, pregame roster projections without touching the V4 picks."""

import datetime as dt
import hashlib
import json

import pandas as pd
from scipy.special import expit, logit

from scripts.paired_review import app_capture, review
from scripts.player_trial import earlier_boxes
from scripts.season_trial import same_fixture
from scripts.shadow_hockey_v4 import first_write, upcoming
from services.offseason import checked_roster
from services.player_development import rolling
from services.skater_value import scoring_box

SPEC = {
    "nhl": "1dbff6b8bd735a28e1fd67f6d7cb81c84bab932b48af457d92feb276c0e9203e",
    "whl": "8d107b1b1e908889ed707e1a5fbf61e1d67ec1f084f34d20a4f8188a99044cb4",
}


def project(games, fixtures, boxes, spec):
    """Use only earlier finals. The target date may have multiple fixtures."""
    if (
        games.empty
        or fixtures.empty
        or games.game_date.max() >= fixtures.game_date.min()
        or fixtures.game_date.nunique() != 1
    ):
        raise ValueError("Invalid development cutoff")
    schedule = pd.concat([games, fixtures], ignore_index=True)
    if schedule.game_id.duplicated().any() or not schedule.game_date.is_monotonic_increasing:
        raise ValueError("Unordered or repeated games")
    teams = pd.concat(
        [
            schedule[["game_date", side + "_team_id"]].set_axis(["day", "team"], axis=1)
            for side in ("home", "away")
        ]
    )
    if teams.duplicated().any():
        raise ValueError("Team appears twice on one date")
    usable = {}
    for game in games.itertuples():
        box = boxes.get(game.game_id)
        if checked_roster(game, box, spec["league"])[0]:
            scores = scoring_box(box)
            if scores:
                usable[game.game_id] = scores
    ages = {int(k): v for k, v in spec["ages"].items()}
    edges = rolling(schedule, usable, ages, spec["omitted"], ({}, {}, {}), spec["replacement"])
    offsets = {}
    for g in fixtures.itertuples():
        home, away = str(g.home_team_id), str(g.away_team_id)
        if home not in spec["clubs"] or away not in spec["clubs"] or g.game_id not in edges["usable"]:
            continue
        changes = {
            "plain": spec["plain"] * edges["plain_prior"][g.game_id],
            "age": spec["age"] * edges["age_prior"][g.game_id],
        }
        if spec["league"] == "nhl":
            counts = [
                ((games.home_team_id == team) | (games.away_team_id == team)).sum()
                for team in (g.home_team_id, g.away_team_id)
            ]
            changes["events"] = (spec["clubs"][home] - spec["clubs"][away]) * 2 ** (
                -(sum(counts) / 2 - 3) / 20
            )
        offsets[g.game_id] = changes
    return offsets


def original_matches(original, fixture, spec, now):
    return (
        original["league"] == spec["league"]
        and original["model_sha256"] == spec["v4"]
        and original["training_through"] == spec["through"]
        and original["game_date"] == fixture["game_date"].date().isoformat()
        and original.get("features_through") == str(fixture["game_date"].date() - dt.timedelta(days=1))
        and same_fixture(original, fixture)
        and dt.datetime.fromisoformat(original["issued"])
        <= now
        < dt.datetime.fromisoformat(original["scheduled"])
    )


def issue(daily, dest, model_dir, league, day, history, fixtures, spec, schedule):
    folder = daily / "development-trial"
    folder.mkdir(exist_ok=True)
    originals = {}
    now = dt.datetime.now(dt.UTC)
    for game in fixtures.to_dict("records"):
        name = f"{league}-{game['game_id']}.json"
        path = dest / name
        if not path.exists() or (folder / name).exists():
            continue
        pick = json.loads(path.read_bytes())
        if original_matches(pick, game, spec, now):
            originals[game["game_id"]] = pick
    if not originals:
        return
    import joblib

    model = model_dir / "private.joblib"
    if hashlib.sha256(model.read_bytes()).hexdigest() != spec["v4"]:
        raise ValueError("Development model mismatch")
    base = joblib.load(model)["games"]
    games = base[base.year == spec["season"]]
    if not history.empty:
        games = pd.concat([games, history], ignore_index=True)
    if not (games.year == spec["season"]).all() or games.game_date.max().date() >= day:
        raise ValueError("Unexpected development history")
    boxes, digest = earlier_boxes(daily, league, set(games.game_id), now)
    offsets = project(games, fixtures, boxes, spec)
    for gid, original in originals.items():
        if gid not in offsets:
            continue
        p = original["home_probability"][original["challenger"]]
        probabilities = {
            "v4": p,
            **{k: float(expit(logit(p) + v)) if v else p for k, v in offsets[gid].items()},
        }
        issued = dt.datetime.now(dt.UTC)
        if issued >= dt.datetime.fromisoformat(original["scheduled"]):
            continue
        record = {
            k: original[k]
            for k in (
                "league",
                "game_id",
                "game_date",
                "home_team_id",
                "away_team_id",
                "scheduled",
                "model_sha256",
                "features_through",
                "source",
            )
        }
        record.update(
            spec=SPEC[league],
            probabilities=probabilities,
            offsets=offsets[gid],
            original_issued=original["issued"],
            issued=issued.isoformat(),
            box_digest=digest,
            boxes=len(boxes),
            schedule=schedule,
        )
        first_write(folder / f"{league}-{gid}.json", record)


def evaluate(daily, dest, league, rows):
    methods = ["plain", "age"] + (["events"] if league == "nhl" else [])
    return evaluate_pairs(daily / "development-trial", dest, league, rows, SPEC[league], methods)


def evaluate_pairs(folder, dest, league, rows, digest, methods, *, analysis=None):
    fixtures = {g["game_id"]: g for g in rows if g["league_id"] == {"whl": 1, "nhl": 4}[league]}
    result = {"issued": 0, "pending": 0, "excluded": 0, "settled": 0}
    pairs = []
    for path in sorted(folder.glob(f"{league}-*.json")):
        pick = json.loads(path.read_bytes())
        result["issued"] += 1
        g = fixtures.get(pick["game_id"])
        if not g or not g["provider_final"] or g["provider_pending_final"]:
            result["pending"] += 1
            continue
        source = dest / path.name
        original = json.loads(source.read_bytes()) if source.exists() else None
        h, a = g["home_goal_count"], g["away_goal_count"]
        if (
            not original
            or None in (h, a)
            or h == a
            or not g["scheduled_time_utc"]
            or path.name != f"{league}-{g['game_id']}.json"
            or original["league"] != league
            or pick["league"] != league
            or pick["spec"] != digest
            or not same_fixture(pick, g)
            or not same_fixture(original, g)
            or pick["game_date"] != g["game_date"]
            or original["game_date"] != g["game_date"]
            or original["model_sha256"] != pick["model_sha256"]
            or original["home_probability"][original["challenger"]] != pick["probabilities"]["v4"]
            or original["issued"] != pick["original_issued"]
            or not dt.datetime.fromisoformat(original["issued"])
            <= dt.datetime.fromisoformat(pick["issued"])
            < dt.datetime.fromisoformat(pick["scheduled"])
        ):
            result["excluded"] += 1
            continue
        app = app_capture(folder.parent / "season/app" / path.name, g) if league == "whl" else None
        pairs.append(
            {
                "game_id": g["game_id"],
                "game_date": g["game_date"],
                "scheduled": pick["scheduled"],
                "home_goals": h,
                "away_goals": a,
                "home_win": int(h > a),
                "app": app,
                "original_issued": original["issued"],
                "issued": pick["issued"],
                "probabilities": pick["probabilities"],
                "home_team_id": g["home_team_id"],
                "away_team_id": g["away_team_id"],
                "model_sha256": pick["model_sha256"],
            }
        )
    result["settled"] = len(pairs)
    result.update(review(folder, league, digest, pairs, methods))
    if analysis and pairs:
        result["analysis"] = analysis(pairs, methods)
    return result


def run(daily, dest, model_dir, league, day, rows, history, missing, schedule):
    path = daily / "development/pilot" / f"{league}-spec.json"
    if not path.exists():
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPEC[league]:
        raise ValueError("Unrecognized development spec")
    spec = json.loads(raw)
    if spec["through"] < str(day) and day.year - int(day.month < 7) == spec["season"]:
        blocked = {g[k] for g in rows if g["game_id"] in missing for k in ("home_team_id", "away_team_id")}
        fixtures = upcoming(
            [
                g
                for g in rows
                if g["game_date"] == str(day)
                and not blocked.intersection((g["home_team_id"], g["away_team_id"]))
            ],
            league,
            dt.datetime.now(dt.UTC),
            day - dt.timedelta(days=1),
        )
        if not fixtures.empty:
            issue(daily, dest, model_dir, league, day, history, fixtures, spec, schedule)
    return evaluate(daily, dest, league, rows)
