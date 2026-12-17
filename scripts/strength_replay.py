"""Compare linked and independent opponent ratings on an immutable hockey archive."""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from scripts.compare_hockey_history import load_games, paired_interval
from scripts.offseason_replay import validate_games, verify
from scripts.season_replay import select
from scripts.train_hockey_v4 import candidates, estimate, replay, scores
from services.hockey_v4 import features
from services.schedule_strength import CONTEXT, LOCAL, adjusted


def specification(league):
    standard = candidates(league)["combined"]
    optional = standard[3:]
    return {
        "team": standard,
        "independent": LOCAL + optional,
        "linked": CONTEXT + optional,
        "augmented": standard + CONTEXT,
    }


def compare(data, names):
    return {
        "scores": scores(data, names),
        "paired": {name: paired_interval(data, "v4", name) for name in names if name != "v4"},
        "linked_vs_independent": paired_interval(data, "independent", "linked"),
        "linked_vs_team": paired_interval(data, "team", "linked"),
    }


def freeze(frame, variants):
    output = {}
    for name, columns in variants.items():
        estimator = estimate(name).fit(frame[columns], frame.home_win)
        scaler = estimator["scaler"]
        w = estimator["clf"].coef_[0] / scaler.scale_
        intercept = estimator["clf"].intercept_[0] - scaler.mean_ @ w
        np.testing.assert_allclose(
            expit(frame[columns].values @ w + intercept),
            estimator.predict_proba(frame[columns])[:, 1],
            rtol=0,
            atol=1e-10,
        )
        output[name] = {"weights": dict(zip(columns, w.tolist(), strict=True)), "intercept": float(intercept)}
    return output


def run(root, dest):
    manifest = verify(root)
    dest.mkdir(parents=True, exist_ok=False)
    results = {}
    for league in ("whl", "nhl"):
        model = root / "models/20261214" / league
        bundle = joblib.load(model / "private.joblib")
        _, games = load_games(root / "baseline", league)
        validate_games(games)
        pd.testing.assert_frame_equal(games, bundle["games"])
        frame = (
            games.set_index("game_id")[["year", "game_date", "home_win"]]
            .join(features(games, league, bundle["quality"], bundle["goalies"]))
            .join(adjusted(games))
        )
        if not np.isfinite(frame.drop(columns="game_date")).all().all():
            raise ValueError("Incomplete inputs")
        variants = specification(league)
        labels = ["v4", *variants] + (["blend_linked", "blend_augmented"] if league == "nhl" else [])
        result = {"credit": "NHL and MoneyPuck.com" if league == "nhl" else "WHL, HockeyTech"}
        for split, years in (("development", range(2015, 2025)), ("evaluation", range(2025, 2027))):
            reference = pd.read_csv(model / f"{split}.csv", index_col="game_id", parse_dates=["game_date"])
            predictions = replay(frame, variants, years)
            if not predictions[["game_date", "year", "home_win"]].equals(
                reference[["game_date", "year", "home_win"]]
            ):
                raise ValueError("Reference game mismatch")
            predictions["v4"] = reference[bundle["challenger"]]
            if league == "nhl":
                for name in ("linked", "augmented"):
                    predictions["blend_" + name] = replay(frame, {"blend": variants[name]}, years).blend
            np.testing.assert_allclose(predictions.team, reference.combined, atol=1e-10, rtol=0)
            result[split] = compare(predictions, labels)
            if split == "development":
                screen = {key: result[split]["scores"][key] for key in ("v4", "linked", "augmented")}
                result["qualified"] = select(screen)
            result.setdefault("years", {}).update(
                {str(y): scores(s, labels) for y, s in predictions.groupby("year")}
            )
            predictions.to_csv(dest / f"{league}-{split}.csv.gz", compression={"method": "gzip", "mtime": 0})
            print(
                league,
                split,
                {k: s["correct"] for k, s in result[split]["scores"].items()},
                result["qualified"],
                flush=True,
            )
        results[league] = result
        spec = {
            "through": bundle["through"],
            "league": league,
            "v4": manifest[f"models/20261214/{league}/private.joblib"],
            "models": freeze(frame, variants),
        }
        (dest / f"{league}-spec.json").write_text(json.dumps(spec, sort_keys=True, allow_nan=False))
    for name, obj in [("inputs", manifest), ("report", results)]:
        (dest / f"{name}.json").write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest)
