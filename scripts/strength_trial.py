"""Private NHL schedule-strength forecasts using the same earlier facts as V4."""

import datetime as dt
import hashlib
import json
import math

import joblib
import pandas as pd
from scipy.special import expit

from scripts.development_trial import evaluate_pairs, original_matches
from scripts.shadow_hockey_v4 import first_write, upcoming
from services.schedule_strength import adjusted

SPEC = "8d88a4743532e95e39e44369a97b78cac915f6d213c4fbe8c4025db4062eca81"


def price(inputs, models):
    result = {}
    for name, model in models.items():
        z = model["intercept"] + sum(inputs[col] * w for col, w in model["weights"].items())
        if not math.isfinite(z):
            raise ValueError("Invalid schedule forecast")
        result[name] = float(expit(z))
    return result


def issue(folder, dest, model_dir, history, fixtures, spec, schedule):
    sources = {}
    now = dt.datetime.now(dt.UTC)
    for game in fixtures.to_dict("records"):
        name = f"nhl-{game['game_id']}.json"
        path = dest / name
        if not path.exists() or (folder / name).exists():
            continue
        original = json.loads(path.read_bytes())
        if original_matches(original, game, spec, now) and original.get("snapshot") == schedule:
            sources[game["game_id"]] = original
    if not sources:
        return
    path = model_dir / "private.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["v4"]:
        raise ValueError("Unexpected V4 model")
    bundle = joblib.load(path)
    games = bundle["games"]
    if not history.empty:
        games = pd.concat([games, history], ignore_index=True)
    linked = adjusted(games, fixtures)
    folder.mkdir(exist_ok=True, parents=True)
    for gid, original in sources.items():
        inputs = original["features"]
        model = original["challenger"]
        p = original["home_probability"][model]
        x = pd.DataFrame([inputs])[bundle["columns"][model]]
        if abs(float(bundle["models"][model].predict_proba(x)[0, 1]) - p) > 1e-10:
            raise ValueError("V4 prediction did not reproduce")
        extra = linked.loc[gid].to_dict()
        probabilities = {"v4": p, **price(inputs | extra, spec["models"])}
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
            original_issued=original["issued"],
            issued=issued.isoformat(),
            spec=SPEC,
            probabilities=probabilities,
            extra=extra,
            schedule=schedule,
        )
        first_write(folder / f"nhl-{gid}.json", record)


def run(daily, dest, model_dir, day, rows, history, missing, schedule):
    path = daily / "strength/final/nhl-spec.json"
    if not path.exists():
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPEC:
        raise ValueError("Unexpected strength model")
    spec = json.loads(raw)
    folder = daily / "strength-trial"
    if not missing and spec["through"] < str(day) < "2027-07-01":
        fixtures = upcoming(
            [g for g in rows if g["game_date"] == str(day)],
            "nhl",
            dt.datetime.now(dt.UTC),
            day - dt.timedelta(days=1),
        )
        if not fixtures.empty:
            issue(folder, dest, model_dir, history, fixtures, spec, schedule)
    return evaluate_pairs(folder, dest, "nhl", rows, SPEC, list(spec["models"]))
