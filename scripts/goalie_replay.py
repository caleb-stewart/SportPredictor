"""Test forecastable rotation features separately from a retrospective starter diagnostic."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from scripts.compare_hockey_history import paired_interval
from scripts.train_hockey_v4 import scores
from scripts.v4_review import model_digest
from services.goalie_rotation import COLUMNS, rotation_summary, samples
from services.hockey_v4 import BASE, FORM, NET, XG, features
from services.trainer import build_base_estimator


def model(train):
    train = train[train.known]
    return build_base_estimator().set_params(clf__C=0.1).fit(train[COLUMNS], train.label)


def predictions(frame, summary):
    for field in ("expected", "actual"):
        sides = summary[field].unstack().reindex(frame.index).fillna(0)
        frame[field] = sides.H - sides.R
    common = BASE + FORM + XG
    groups = {
        "without": common,
        "rotation_v4": common + NET,
        "learned": common + ["expected"],
        "diagnostic": common + ["actual"],
    }
    out = []
    for year in range(2015, 2027):
        train = frame[(frame.year >= 2010) & (frame.year < year)]
        test = frame[frame.year == year]
        if train.game_date.max() >= test.game_date.min():
            raise ValueError("Training overlaps test")
        result = test[["game_date", "year", "home_win"]].copy()
        for name, cols in groups.items():
            fit = build_base_estimator().fit(train[cols], train.home_win)
            result[name] = fit.predict_proba(test[cols])[:, 1]
        out.append(result)
    return pd.concat(out), groups


def calibrate(model_dir, summary):
    # Fit only on earlier out-of-season V4 predictions. This uses the identity
    # of the eventual starter as a stand-in for an announcement, never as a live feed.
    change = (summary.actual - summary.original).where(summary.listed.eq(1)).unstack()
    shift = 30 * (change.H - change.R)

    def read(split):
        frame = pd.read_csv(model_dir / f"{split}.csv", index_col="game_id", parse_dates=["game_date"])
        frame["shift"] = shift
        return frame.dropna(subset=["shift"])

    train = read("development")
    test = read("evaluation")
    if train.year.max() >= test.year.min():
        raise ValueError("Calibration overlaps evaluation")

    def loss(weight):
        x = logit(train.blend) + weight * train["shift"]
        return np.mean(np.logaddexp(0, x) - train.home_win * x)

    fitted = minimize_scalar(loss, bounds=(0, 1), method="bounded")
    if not fitted.success:
        raise ValueError("Starter calibration did not converge")
    result = {"coefficient": float(fitted.x)}
    for label, frame in (("development", train), ("evaluation", test)):
        frame = frame.copy()
        frame["adjusted"] = expit(logit(frame.blend) + fitted.x * frame["shift"])
        result[label] = {
            "scores": scores(frame, ["blend", "adjusted"]),
            "paired": paired_interval(frame, "blend", "adjusted"),
        }
    return result


def run(model_dir, dest):
    path = model_dir / "private.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest() != model_digest(model_dir):
        raise ValueError("Invalid private archive")
    bundle = joblib.load(path)
    games = bundle["games"]
    records = bundle["goalies"]
    if bundle["league"] != "nhl":
        raise ValueError("Expected NHL")
    sked = samples(games, records)
    summaries = []
    for year in range(2010, 2027):
        train = sked[sked.year < year]
        test = sked[sked.year == year]
        p = model(train).predict_proba(test[COLUMNS])[:, 1]
        summaries.append(rotation_summary(test, p))
    summary = pd.concat(summaries)
    frame = games.set_index("game_id")[["year", "game_date", "home_win"]].join(
        features(games, "nhl", bundle["quality"], records)
    )
    picks, groups = predictions(frame, summary)
    result = {
        "credit": "NHL and MoneyPuck.com",
        "through": bundle["through"],
        "diagnostic": "Actual starters are known only retrospectively. Never use for pregame picks.",
    }
    for name, part in [
        ("development", picks[picks.year < 2025]),
        ("evaluation", picks[picks.year >= 2025]),
        ("2025", picks[picks.year == 2025]),
        ("2026", picks[picks.year == 2026]),
    ]:
        side = summary[summary.index.get_level_values("game_id").isin(part.index) & summary.known]
        hit = {k: int(side[k].sum()) for k in ("model_hit", "v4_hit", "listed")}
        hit.update(sides=len(side), possible_sides=len(part) * 2)
        metrics = scores(part, groups)
        result[name] = {
            "starter": hit,
            "winners": metrics,
            "paired": {
                col: paired_interval(part, "rotation_v4", col) for col in groups if col != "rotation_v4"
            },
        }
        print(name, hit, {k: (v["correct"], round(v["log_loss"], 6)) for k, v in metrics.items()})
    result["calibration"] = calibrate(model_dir, summary)
    dest.mkdir(parents=True, exist_ok=False)
    summary.to_csv(dest / "rotation.csv")
    picks.to_csv(dest / "picks.csv")
    (dest / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    fit = model(sked)
    coef = fit["clf"].coef_[0] / fit["scaler"].scale_
    intercept = float(fit["clf"].intercept_[0] - coef @ fit["scaler"].mean_)
    spec = {
        "through": bundle["through"],
        "weights": dict(zip(COLUMNS, coef.tolist(), strict=True)),
        "intercept": intercept,
    }
    np.testing.assert_allclose(
        1 / (1 + np.exp(-(sked[COLUMNS].values @ coef + intercept))),
        fit.predict_proba(sked[COLUMNS])[:, 1],
        atol=1e-10,
    )
    (dest / "ranker.json").write_text(json.dumps(spec, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.model_dir, args.dest)
