"""Combine validated pregame forecasts. Standard library for the Home Lab."""
import math

from services.nhl_turnaround import effects

NAMES = ("likelihood", "v4", "poisson", "linked", "season", "k10_r50__svm", "linked__svm", "single", "joint")


def pooled(inputs, spec):
    values = [inputs[key] for key in NAMES]
    if not all(type(v) in (int, float) and 0 < v < 1 for v in values):
        raise ValueError("Missing or invalid probability")
    z = sum(w*math.log(p/(1-p)) for w, p in zip(spec["weights"], values, strict=True))
    return 1/(1+math.exp(-z))


def estimate(inputs, spec, home, away, now, history):
    mean = pooled(inputs, spec)
    values = [inputs[key] for key in NAMES]
    votes = sum(v >= .5 for v in values)
    if votes not in (0, len(values)):
        return mean, "split"
    if not history.get(home) or not history.get(away):
        return values[0], "no_history"
    h, a = [effects(t, home, now, history[t][-9:]) for t in (home, away)]
    delta = [x-y for pair in zip(h, a, strict=True) for x, y in zip(*pair, strict=True)]
    shift = sum(v*w for v, w in zip(delta, spec["timing"], strict=True))
    p = values[0]
    return 1/(1+math.exp(-shift)*(1-p)/p), "unanimous"
