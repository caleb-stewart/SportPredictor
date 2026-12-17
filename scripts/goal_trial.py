"""Pregame WHL goal forecasts scored separately from the baseline picks."""

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd

from scripts.development_trial import evaluate_pairs
from scripts.goal_replay import design, matchups, win_probability
from scripts.paired_forecast import issue_paired
from scripts.shadow_hockey_v4 import upcoming

SPEC = "242113e5821de81e00a1a6ef6e12c1a0639486b61378d0ab726e8f2703429821"
END = "2027-07-01"


def forecast(inputs, extra, spec, p):
    frame = pd.DataFrame([inputs | extra])
    rates = {}
    for side in ("home", "away"):
        x = design(frame, spec["columns"], side)[0]
        rates[side] = float(np.exp(x @ spec["weights"] + spec["intercept"]))
    if not all(0 < value < 50 for value in rates.values()):
        raise ValueError("Invalid goal forecast")
    chance = float(win_probability(rates["home"], rates["away"]))
    return {"poisson": chance, "pool": (p + chance) / 2}, rates


def run(daily, dest, model_dir, day, rows, history, missing, schedule):
    path = daily / "goals/final/whl-spec.json"
    if not path.exists():
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPEC:
        raise ValueError("Unexpected goal model")
    spec = json.loads(raw)
    folder = daily / "goal-trial"
    if not missing and spec["through"] < str(day) < END:
        fixtures = upcoming(
            [g for g in rows if g["game_date"] == str(day)],
            "whl",
            dt.datetime.now(dt.UTC),
            day - dt.timedelta(days=1),
        )
        if not fixtures.empty:
            issue_paired(
                folder,
                dest,
                model_dir,
                history,
                fixtures,
                spec,
                schedule,
                digest=SPEC,
                features=matchups,
                forecast=forecast,
            )
    return evaluate_pairs(folder, dest, "whl", rows, SPEC, ["pool", "poisson"])
