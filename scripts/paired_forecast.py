"""Write one prospectively matched forecast per original V4 receipt."""

import datetime as dt
import hashlib
import json

import joblib
import pandas as pd

from scripts.development_trial import original_matches
from scripts.shadow_hockey_v4 import first_write


def issue_paired(folder, dest, model_dir, history, fixtures, spec, schedule, *, digest, features, forecast):
    league = spec["league"]
    sources = {}
    now = dt.datetime.now(dt.UTC)
    for game in fixtures.to_dict("records"):
        name = f"{league}-{game['game_id']}.json"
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
    extra_features = features(games, fixtures)
    folder.mkdir(exist_ok=True, parents=True)
    for gid, original in sources.items():
        inputs = original["features"]
        model = original["challenger"]
        p = original["home_probability"][model]
        x = pd.DataFrame([inputs])[bundle["columns"][model]]
        if abs(float(bundle["models"][model].predict_proba(x)[0, 1]) - p) > 1e-10:
            raise ValueError("V4 prediction did not reproduce")
        extra = extra_features.loc[gid].to_dict()
        predictions, detail = forecast(inputs, extra, spec, p)
        probabilities = {"v4": p, **predictions}
        if "v4" in predictions or not all(0 < value < 1 for value in probabilities.values()):
            raise ValueError("Invalid pregame probabilities")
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
            spec=digest,
            probabilities=probabilities,
            extra=extra,
            schedule=schedule,
        )
        if detail:
            record["detail"] = detail
        first_write(folder / f"{league}-{gid}.json", record)
