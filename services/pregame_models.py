"""Regularized changes to a frozen V4 probability and fixed confidence bands."""

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from services.hockey_v4 import BASE, FORM, NET, SPECIAL, XG
from services.pregame_strength import GOALIES, PLAYERS, SKATERS

LEVELS = (0.55, 0.60, 0.70)


def close(p):
    return (p >= 0.45) & (p <= 0.55)


def plans(league):
    team = BASE + FORM + (XG + NET if league == "nhl" else SPECIAL)
    return {
        "skaters": SKATERS,
        "goalies": GOALIES,
        "players": PLAYERS,
        "all_inputs": team + PLAYERS,
        "close_team": team,
        "close_players": PLAYERS,
        "close_full": team + PLAYERS,
    }


def fit(frame, league):
    models = {}
    for name, cols in plans(league).items():
        sample = frame[frame.usable]
        if name.startswith("close_"):
            sample = sample[close(sample.v4)]
        if len(sample) < 200 or sample.home_win.nunique() != 2:
            raise ValueError("Insufficient training history")
        x = sample[cols].to_numpy(dtype=float)
        mu, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale == 0] = 1
        z = np.column_stack([np.ones(len(x)), (x - mu) / scale])
        y = sample.home_win.to_numpy(dtype=float)
        offset = logit(sample.v4.to_numpy())

        # Gaussian prior, standard deviation 0.05 log odds per training SD.
        def objective(w, z=z, y=y, offset=offset):
            score = offset + z @ w
            loss = np.sum(np.logaddexp(0, score) - y * score) + 200 * (w @ w)
            return loss, z.T @ (expit(score) - y) + 400 * w

        result = minimize(objective, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True, tol=1e-12)
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError("Adjustment fit failed")
        coef = result.x[1:] / scale
        models[name] = {
            "intercept": float(result.x[0] - mu @ coef),
            "weights": dict(zip(cols, coef.tolist(), strict=True)),
            "games": len(sample),
        }
    return models


def tier(p):
    if not 0 < p < 1:
        raise ValueError("Invalid probability")
    return ("even", "slight", "moderate", "strong")[sum(max(p, 1 - p) >= t for t in LEVELS)]


def predict(p, inputs, models):
    tier(p)
    forecasts = {}
    for name, model in models.items():
        if not inputs["usable"] or (name.startswith("close_") and not close(p)):
            forecasts[name] = p
            continue
        delta = model["intercept"] + math.fsum(w * inputs[k] for k, w in model["weights"].items())
        forecasts[name] = float(expit(logit(p) + delta))
        tier(forecasts[name])
    return forecasts


def confidence(frame, name):
    p = frame[name].to_numpy()
    if not len(p) or not ((p > 0) & (p < 1)).all():
        raise ValueError("Invalid probability sample")
    q = np.maximum(p, 1 - p)
    hits = (p >= 0.5) == frame.home_win.to_numpy()
    ref = frame.v4.ge(0.5).eq(frame.home_win).to_numpy()

    def summary(mask):
        n = int(mask.sum())
        out = {"games": n, "coverage": n / len(q)}
        if n:
            rate, avg = float(hits[mask].mean()), float(q[mask].mean())
            out.update(
                correct=int(hits[mask].sum()),
                v4_correct=int(ref[mask].sum()),
                accuracy=rate,
                predicted=avg,
                gap=rate - avg,
                brier=float(np.mean((hits[mask] - q[mask]) ** 2)),
            )
        return out

    bins = np.searchsorted(LEVELS, q, side="right")
    return {
        "all": summary(q >= 0.5),
        "bands": [summary(bins == k) for k in range(4)],
        "selected": [summary(q >= t) for t in LEVELS],
        "skipped": [summary(q < t) for t in LEVELS],
    }
