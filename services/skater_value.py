"""Offseason changes in expected skater scoring, using only completed earlier games."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

METHODS = ("count", "departures", "net", "neutral")


def scoring_box(box):
    """Called after roster and team goal validation. Allow at most two assists per goal."""
    out = {}
    for side in ("home", "away"):
        players = box[side]["skaters"]
        goals = sum(p["goals"] for p in players)
        if sum(p["assists"] for p in players) > 2 * goals or any(
            p["goals"] + p["assists"] > goals for p in players
        ):
            return None
        out[side] = {p["id"]: p["goals"] + 0.5 * p["assists"] for p in players}
    return out


@dataclass(frozen=True)
class Prior:
    mean: float
    rates: dict
    closing: dict


def prior_season(history):
    """Use the same final 36 scheduled games per club, including gaps in that window."""
    totals, appearances = Counter(), Counter()
    closing = {}
    for team, games in history.items():
        window = games[-36:]
        if len(window) < 36 or sum(bool(r) for r in window) < 30:
            continue
        closing[team] = window[-8:]
        for roster in window:
            if roster:
                totals.update(roster)
                appearances.update(roster.keys())
    if not appearances or len(closing) != len(history):
        return None
    mean = sum(totals.values()) / sum(appearances.values())
    rates = {pid: (totals[pid] + 15 * mean) / (n + 15) for pid, n in appearances.items()}
    return Prior(mean, rates, closing)


def slots(games):
    # Compare a standardized 18-skater lineup even when a club dresses fewer players.
    count = Counter(pid for roster in games if roster for pid in roster)
    return Counter({pid: 18 * n / count.total() for pid, n in count.items()})


@dataclass(frozen=True)
class Change:
    replaced: float
    unknown: float
    before: float
    retained: float
    lost: float
    acquired: float
    count: float
    departures: float
    net: float
    neutral: float


def movement(prior, team, opening):
    if prior is None or team not in prior.closing or len(opening) != 3:
        return None
    last = prior.closing[team]
    if sum(bool(r) for r in last) < 6 or sum(bool(r) for r in opening) < 2:
        return None
    old, new = slots(last), slots(opening)
    # Counter subtraction keeps only positive differences. A change in dressing
    # frequency is a fractional move, even if the player stayed with the club.
    gone, added = old - new, new - old
    replaced = gone.total()
    unknown = sum(n for pid, n in added.items() if pid not in prior.rates)
    before = sum(n * prior.rates[pid] for pid, n in old.items())
    lost = sum(n * prior.rates[pid] for pid, n in gone.items())
    acquired = sum(n * prior.rates[pid] for pid, n in added.items() if pid in prior.rates)
    replacement = 0.75 * prior.mean
    return Change(
        replaced,
        unknown,
        before,
        before - lost,
        lost,
        acquired,
        count=replaced * (replacement - prior.mean),
        departures=replaced * replacement - lost,
        net=acquired + unknown * replacement - lost,
        neutral=acquired + unknown * prior.mean - lost,
    )


def fit_slope(training):
    """Penalize large offsets with a zero-centered normal prior of scale 0.30."""
    if len(training) < 400 or training.home_win.nunique() != 2:
        return None
    base = logit(training.v4.to_numpy())
    x = training.discounted_net.to_numpy()
    y = training.home_win.to_numpy()

    def derivative(slope):
        return np.dot(x, expit(base + slope * x) - y) + slope / 0.30**2

    if derivative(0) >= 0:
        return 0.0
    if derivative(0.90) <= 0:
        return 0.90
    return float(brentq(derivative, 0, 0.90))


def learn(frame):
    """Refit before each season from completed seasons with eligible matchups."""
    predictions = frame.v4.copy()
    fits = {}
    for year, season in frame.groupby("year"):
        if not season.eligible.any():
            continue
        training = frame[frame.eligible & (frame.year < year)]
        if not training.empty and training.game_date.max() >= season.game_date.min():
            raise ValueError("Training crossed season boundary")
        slope = fit_slope(training)
        fits[str(year)] = {"training_games": len(training), "slope": slope}
        if slope:
            offset = season.discounted_net * slope
            predictions.loc[season.index] = expit(logit(season.v4) + offset).where(offset != 0, season.v4)
    return predictions, fits


def replay(games, boxes, picks):
    """Freeze each team's change after game three. Never use a target box to rate that game."""
    if not games.game_date.is_monotonic_increasing or games.game_id.duplicated().any():
        raise ValueError("Invalid game order")
    if not picks.index.equals(pd.Index(games.game_id)):
        raise ValueError("Unexpected prediction sequence")
    history = defaultdict(list)
    previous = None
    rows, teams = [], []
    last_day = None
    seen = set()
    for year, season in games.groupby("year", sort=False):
        prior = prior_season(history) if previous == year - 1 else None
        previous = year
        history = defaultdict(list)
        changes = {}
        for g in season.itertuples():
            if g.game_date != last_day:
                seen.clear()
                last_day = g.game_date
            home, away = g.home_team_id, g.away_team_id
            if home == away or seen.intersection((home, away)):
                raise ValueError("Ambiguous same-day fixture")
            seen.update((home, away))
            h, a = changes.get(home), changes.get(away)
            nh, na = len(history[home]), len(history[away])
            eligible = h is not None and a is not None
            row = {
                "game_id": g.game_id,
                "home_team_id": home,
                "away_team_id": away,
                "home_games": nh,
                "away_games": na,
                "eligible": eligible,
            }
            for method in METHODS:
                row[method + "_edge"] = getattr(h, method) - getattr(a, method) if eligible else 0.0
            rows.append(row)
            for side, team in (("home", home), ("away", away)):
                history[team].append(boxes.get(g.game_id, {}).get(side))
                if len(history[team]) == 3:
                    change = movement(prior, team, history[team])
                    if change is not None:
                        changes[team] = change
                        teams.append(
                            dict(
                                year=year,
                                team=team,
                                through=g.game_date.date().isoformat(),
                                league_mean=prior.mean,
                                **asdict(change),
                            )
                        )
    frame = picks.join(pd.DataFrame(rows).set_index("game_id"), validate="one_to_one")
    if not frame.v4.between(0, 1, inclusive="neither").all():
        raise ValueError("Invalid forecast")
    # Same log-odds slope and time discount across every comparison.
    elapsed = (frame.home_games + frame.away_games) / 2 - 3
    for name in METHODS:
        offset = 0.30 * frame[name + "_edge"] * 2 ** (-elapsed / 20)
        frame[name] = expit(logit(frame.v4) + offset).where(offset != 0, frame.v4)
    frame["discounted_net"] = frame.net_edge * 2 ** (-elapsed / 20)
    frame["learned"], fits = learn(frame)
    return frame, teams, fits
