"""Prequential comparisons. Every member must itself be an out-of-time forecast."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit, softmax

MEMBERS = ["v4", "linked", "poisson", "season"]
METHODS = ["equal", "likelihood", "disagreement", "v4_cal", "v4_team", "equal_cal", "equal_team"]


class Correction:
    """Discounted logistic offset with a Gaussian prior and daily Fisher updates."""

    def __init__(self):
        self.prior = np.diag([100.0, 36.0])
        self.precision = self.prior.copy()
        self.coef = np.zeros(2)
        self.team = {}

    def step(self, probabilities, home, away, y, gap):
        z = logit(probabilities)
        x = np.column_stack([np.ones(len(z)), z])
        retention = 0.5 ** (gap / 180)
        info = retention * self.precision
        self.precision = info + (1 - retention) * self.prior
        self.coef = np.linalg.solve(self.precision, info @ self.coef)
        calibrated = expit(z + x @ self.coef)
        for team in self.team:
            self.team[team] *= 0.5 ** (gap / 40)
        shift = np.array([self.team.get(h, 0.0) - self.team.get(a, 0.0) for h, a in zip(home, away)])
        adjusted = expit(z + shift)
        # Apply each outcome only after generating both forecasts.
        self.precision += (x.T * (calibrated * (1 - calibrated))) @ x
        self.coef += np.linalg.solve(self.precision, x.T @ (y - calibrated))
        for h, a, err in zip(home, away, y - adjusted):
            self.team[h] = self.team.get(h, 0.0) + 0.025 * err
            self.team[a] = self.team.get(a, 0.0) - 0.025 * err
        return calibrated, adjusted


def chronological(frame):
    if (frame.index.has_duplicates or not frame.game_date.is_monotonic_increasing
            or frame.game_date.isna().any() or not frame.home_win.isin([0, 1]).all()):
        raise ValueError("Need unique, dated and ordered games with binary labels")
    p = frame[MEMBERS].to_numpy(float)
    if not ((p > 0) & (p < 1)).all():
        raise ValueError("Missing or invalid forecast")
    home, away = frame.home_team_id.to_numpy(), frame.away_team_id.to_numpy()
    labels = frame.home_win.to_numpy(float)
    weights = np.zeros((2, len(MEMBERS)))
    result = np.empty((len(frame), len(METHODS)))
    corrections = [Correction(), Correction()]
    last = None
    for date, ix in frame.groupby("game_date", sort=False).indices.items():
        gap = (date - last).days if last is not None else 0
        last = date
        weights *= 0.5 ** (gap / 365)
        picks = p[ix]
        y = labels[ix]
        mean = picks.mean(axis=1)
        result[ix, 0] = mean
        result[ix, 1:3] = picks @ softmax(weights, axis=1).T
        for i, base in enumerate([picks[:, 0], mean]):
            cal, team = corrections[i].step(base, home[ix], away[ix], y, gap)
            result[ix, 3 + 2*i] = cal
            result[ix, 4 + 2*i] = team
        weights[0] += 0.5 * np.log(np.where(y[:, None], picks, 1 - picks)).sum(axis=0)
        weights[1] += 0.05 * ((picks >= 0.5) == y[:, None]).sum(axis=0)
        weights -= weights.mean(axis=1, keepdims=True)
    return pd.DataFrame(result, columns=METHODS, index=frame.index)


def likelihood_state(frame, prior=None):
    """Advance the likelihood mixture using only completed earlier dates."""
    state = np.zeros(len(MEMBERS)) if prior is None else np.array(prior["log_weights"], dtype=float)
    last = None if prior is None else pd.Timestamp(prior["date"])
    if frame.empty or frame.index.has_duplicates or frame.game_date.isna().any() or not frame.game_date.is_monotonic_increasing:
        raise ValueError("Invalid update order")
    probabilities = frame[MEMBERS].to_numpy()
    labels = frame.home_win.to_numpy()
    if not ((probabilities > 0) & (probabilities < 1)).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError("Invalid update values")
    for day, ix in frame.groupby("game_date", sort=False).indices.items():
        if last is not None:
            if last >= day:
                raise ValueError("Update already applied")
            state *= 0.5 ** ((day - last).days / 365)
        p = probabilities[ix]
        state += 0.5 * np.log(np.where(labels[ix, None], p, 1 - p)).sum(axis=0)
        state -= state.mean()
        last = day
    return {"date": str(last.date()), "log_weights": state.tolist()}


def likelihood_weights(state, day):
    gap = (pd.Timestamp(day) - pd.Timestamp(state["date"])).days
    if gap <= 0:
        raise ValueError("Same-day or future outcome in forecast")
    return softmax(np.array(state["log_weights"]) * 0.5 ** (gap / 365))
