"""Private NHL schedule-strength forecasts using the same earlier facts as V4."""

import datetime as dt
import hashlib
import json
import math

from scipy.special import expit

from scripts.development_trial import evaluate_pairs
from scripts.paired_forecast import issue_paired
from scripts.shadow_hockey_v4 import upcoming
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
    issue_paired(
        folder,
        dest,
        model_dir,
        history,
        fixtures,
        spec,
        schedule,
        digest=SPEC,
        features=adjusted,
        forecast=lambda inputs, extra, spec, p: (price(inputs | extra, spec["models"]), None),
    )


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
