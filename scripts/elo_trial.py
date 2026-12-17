"""Private NHL model comparison using only previously archived V4 pregame data."""

import datetime as dt
import hashlib
import json

from scripts.development_trial import evaluate_pairs
from scripts.elo_freeze import PRIMARY, inputs
from scripts.paired_forecast import issue_paired
from scripts.shadow_hockey_v4 import upcoming
from scripts.strength_trial import price

SPEC = "3cf08a7ab0960c8ff422cfcf1101f79d4771d3d0f16631a4731e048d225bddcb"


def run(daily, dest, model_dir, day, rows, history, missing, schedule):
    path = daily / "rating-lab/elo-frozen/nhl-spec.json"
    if not path.exists():
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPEC:
        raise ValueError("Unverified NHL rating spec")
    spec = json.loads(raw)
    if spec["primary"] != PRIMARY or PRIMARY not in spec["models"]:
        raise ValueError("Unrecognized primary model")
    folder = daily / "elo-trial"
    if not missing and spec["through"] < str(day) < "2027-07-01":
        fixtures = upcoming(
            [g for g in rows if g["game_date"] == str(day)],
            "nhl",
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
                features=inputs,
                forecast=lambda base, extra, s, p: (price(base | extra, s["models"]), None),
            )
    result = evaluate_pairs(folder, dest, "nhl", rows, SPEC, list(spec["models"]))
    result["primary"] = PRIMARY
    return result
