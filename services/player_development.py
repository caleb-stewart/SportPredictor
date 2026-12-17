"""Offline offseason signals with only completed seasons and earlier opening lineups."""

from collections import Counter, defaultdict, deque

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import Ridge

from services.skater_value import replay, slots


def rate(p):
    return (p["goals"] + 0.5 * p["assists"]) / p["gp"]


def predictors(p, year, league):
    age = year - p["born"]
    boundaries = [16, 17, 18, 19] if league == "whl" else [20, 23, 26, 29, 32, 35]
    band = np.searchsorted(boundaries, age)
    return [rate(p), p["gp"] / 80, *[float(i == band) for i in range(len(boundaries) + 1)]]


def growth(seasons, target, league):
    """Compare projected scoring with and without age on identical earlier transitions."""
    x, y = [], []
    for year, players in sorted(seasons.items()):
        if year + 1 >= target or year + 1 not in seasons:
            continue
        for pid, p in players.items():
            q = seasons[year + 1].get(pid)
            if p["born"] and q and min(p["gp"], q["gp"]) >= 10 and p["born"] == q["born"]:
                x.append(predictors(p, year, league))
                y.append(rate(q))
    if len(x) < 100:
        return {}, len(x)
    columns = np.asarray(x)
    plain = Ridge(alpha=1).fit(columns[:, :2], y)
    age = Ridge(alpha=1).fit(columns, y)
    players = {
        pid: predictors(p, target - 1, league)
        for pid, p in seasons[target - 1].items()
        if p["gp"] >= 10 and p["born"]
    }
    if not players:
        return {}, len(x)
    design = np.array(list(players.values()))
    return dict(
        zip(players, zip(plain.predict(design[:, :2]), age.predict(design), strict=True), strict=True)
    ), len(x)


def player_check(seasons, league):
    # Diagnostic only. Target scoring cannot be passed back into game predictions.
    checks = {}
    for year in sorted(seasons):
        predictions, n = growth(seasons, year, league)
        pairs = [
            (a, b, rate(seasons[year][pid]))
            for pid, (a, b) in predictions.items()
            if pid in seasons[year] and seasons[year][pid]["gp"] >= 10
        ]
        if pairs:
            plain, age, y = np.array(pairs).T
            checks[str(year)] = {
                "train": n,
                "players": len(pairs),
                "plain_mae": float(np.abs(plain - y).mean()),
                "age_mae": float(np.abs(age - y).mean()),
                "plain_mse": float(np.mean((plain - y) ** 2)),
                "age_mse": float(np.mean((age - y) ** 2)),
            }
    return checks


def team_lines(games, boxes):
    history = defaultdict(list)
    for g in games.itertuples():
        for side, opp in (("home", "away"), ("away", "home")):
            team = getattr(g, side + "_team_id")
            history[team].append(
                (
                    getattr(g, opp + "_team_id"),
                    getattr(g, side + "_goal_count"),
                    getattr(g, opp + "_shots_on_goal_total"),
                    side == "home",
                    boxes.get(g.game_id, {}).get(side),
                )
            )
    return history


def omissions(history, players):
    # A skater who dressed may have received no official appearance.
    counts = Counter()
    points = Counter()
    for games in history.values():
        for *_, roster in games:
            if roster:
                counts.update(roster.keys())
                points.update(roster)
    return {
        pid
        for pid, n in counts.items()
        if pid not in players
        or n > players[pid]["gp"]
        or points[pid] > players[pid]["goals"] + 0.5 * players[pid]["assists"]
    }


def opposing_context(history, excluded):
    """Opponent allowance and shot generation relative to others at the same venue."""
    by_opponent = defaultdict(list)
    league = defaultdict(list)
    for team, games in history.items():
        for opp, goals, shots, home, _ in games:
            by_opponent[opp, home].append((team, goals, shots))
            league[home].append((goals, shots))
    means = {home: np.mean(values, axis=0) for home, values in league.items()}
    adjustments, counts = Counter(), Counter()
    samples = []
    for team, games in history.items():
        cache = {}
        for opp, goals, shots, home, roster in games[-36:]:
            if not roster:
                continue
            # Remove every meeting with the club being rated from its opponent's average.
            if (opp, home) not in cache:
                other = [(g, s) for t, g, s in by_opponent[opp, home] if t != team]
                expected = (np.sum(other, axis=0) + 15 * means[home]) / (len(other) + 15)
                cache[opp, home] = (np.clip(means[home][0] / expected[0], 0.7, 1.3), expected[1])
            factor, expected_shots = cache[opp, home]
            active = sorted(roster.keys() - excluded)
            for pid in active:
                adjustments[pid] += roster[pid] * (factor - 1)
                counts[pid] += 1
            samples.append((team, active, expected_shots - shots))
    attack = {pid: adjustments[pid] / (n + 15) for pid, n in counts.items()}
    # Center within each team to separate the club's shot suppression from lineup variation.
    index = {pid: i for i, pid in enumerate(sorted(counts))}
    design = np.zeros((len(samples), len(index) + 1))
    club = defaultdict(list)
    for i, (team, players, margin) in enumerate(samples):
        design[i, [index[p] for p in players]] = 1
        design[i, -1] = margin
        club[team].append(i)
    for indices in club.values():
        design[indices] -= design[indices].mean(axis=0)
    if not index:
        return {}, {}
    coeff = Ridge(alpha=80, fit_intercept=False).fit(design[:, :-1], design[:, -1]).coef_
    return attack, {pid: coeff[i] for pid, i in index.items()}


def event_rates(events):
    if not events:
        return {}
    mean = sum(p["blocks"] + p["takeaways"] for p in events.values()) / sum(p["gp"] for p in events.values())
    return {
        pid: (p["blocks"] + p["takeaways"] - mean * p["gp"]) / (p["gp"] + 20) for pid, p in events.items()
    }


def shift(old, new, ids, rates):
    return sum((new[p] - old[p]) * rates.get(p, 0) for p in ids)


def signals(prior, opening, players, events, ages):
    excluded = omissions(prior, players)
    attack, defense = opposing_context(prior, excluded)
    physical = event_rates(events)
    effects = {}
    for team, games in opening.items():
        if team not in prior or len(games) < 3:
            continue
        last = [x[-1] for x in prior[team][-8:]]
        first = [x[-1] for x in games[:3]]
        if sum(map(bool, last)) < 6 or sum(map(bool, first)) < 2:
            continue
        old, new = slots(last), slots(first)
        ids = sorted((old.keys() | new.keys()) - excluded)

        known = [p for p in ids if p in ages and new[p]]
        effects[team] = {
            "opponent": 0.3 * shift(old, new, ids, attack),
            "defense": 0.03 * shift(old, new, ids, defense),
            "age": 0.3 * sum(new[p] * (ages[p][1] - ages[p][0]) for p in known),
            "age_slots": sum(new[p] for p in known),
        }
        if events:
            effects[team]["events"] = 0.03 * shift(old, new, ids, physical)
    return effects, sorted(excluded), (attack, defense, physical)


def experiment(games, boxes, picks, seasons, events, league):
    frame, _, _ = replay(games, boxes, picks)
    names = ["opponent", "defense", "age"] + (["events"] if league == "nhl" else [])
    for name in names:
        frame[name + "_edge"] = 0.0
    history = {}
    audit = {}
    for year, rows in games.groupby("year", sort=True):
        current = team_lines(rows, boxes)
        target = frame[(frame.year == year) & frame.eligible]
        if not target.empty:
            if year - 1 not in history or year - 1 not in seasons:
                raise ValueError("Missing prior season")
            ages, n = growth(seasons, year, league)
            effects, excluded, rates = signals(
                history[year - 1], current, seasons[year - 1], events.get(year - 1), ages
            )
            audit[str(year)] = {"age_training_pairs": n, "omitted": excluded, "teams": effects}
            edges = rolling(rows, boxes, ages, excluded, rates, newcomer_rate(seasons, year))
            for col, values in edges.items():
                frame.loc[target.index, col] = [values.get(i, 0.0) for i in target.index]
            for name in names:
                values = {t: q[name] for t, q in effects.items()}
                edge = target.home_team_id.map(values) - target.away_team_id.map(values)
                if not np.isfinite(edge).all():
                    raise ValueError("Incomplete team comparison")
                frame.loc[target.index, name + "_edge"] = edge
        history[year] = current
    decay = 2 ** (-(0.5 * (frame.home_games + frame.away_games) - 3) / 20)
    features = [name + "_edge" for name in names]
    frame["combined_edge"] = frame[features].sum(axis=1)
    for name in names + ["combined"]:
        offset = decay * frame[name + "_edge"]
        frame[name] = expit(logit(frame.v4) + offset).where(offset != 0, frame.v4)
    # Reintroduce the old scoring adjustment only for this controlled comparison.
    for name in ["opponent", "combined"]:
        offset = decay * frame[name + "_edge"]
        frame["net_" + name] = expit(logit(frame.net) + offset).where(offset != 0, frame.net)
    methods = {
        "recent_plain": ["plain_prior"],
        "recent_age": ["age_prior"],
        "recent_full": ["age_prior", "adjusted", "suppression"] + (["blocks"] if league == "nhl" else []),
    }
    for col in ["plain_prior", "age_prior", "adjusted", "suppression", "blocks", "usable"]:
        if col not in frame:
            frame[col] = 0.0
        frame[col] = frame[col].fillna(0.0)
    frame["usable"] = frame.usable.eq(1)
    for label, cols in methods.items():
        frame[label], fits = learn_recent(frame, cols)
        for year, fit in fits.items():
            audit[year][label] = fit
    return frame, audit, names + ["combined", "net", "net_opponent", "net_combined", *methods]


def newcomer_rate(seasons, year):
    # A skater with fewer than ten prior appearances has a different baseline.
    pool = []
    for y, players in seasons.items():
        if y >= year or y - 1 not in seasons:
            continue
        for pid, p in players.items():
            if p["gp"] >= 10 and seasons[y - 1].get(pid, {}).get("gp", 0) < 10:
                pool.append(rate(p))
    return float(np.mean(pool)) if pool else 0.30


def rolling(games, boxes, ages, excluded, rates, replacement):
    """Proxy for an upcoming lineup from the last eight scheduled games. No current roster."""
    appearances, points = Counter(), Counter()
    recent = defaultdict(lambda: deque(maxlen=8))
    excluded = set(excluded)
    edges = {k: {} for k in ("plain_prior", "age_prior", "adjusted", "suppression", "blocks", "usable")}

    def value(team):
        last = recent[team]
        if len(last) < 3 or sum(bool(r) for r in last) < max(2, len(last) - 2):
            return None
        total = np.zeros(5)
        for pid, n in slots(last).items():
            plain, age = (
                ages.get(pid, (replacement, replacement))
                if pid not in excluded
                else (replacement, replacement)
            )
            volume = appearances[pid]
            adjustment, defense, events = [x.get(pid, 0) for x in rates]
            total += n * np.array(
                [
                    0.30 * (points[pid] + 25 * plain) / (25 + volume),
                    0.30 * (points[pid] + 25 * age) / (25 + volume),
                    0.30 * adjustment * 25 / (25 + volume),
                    0.03 * defense,
                    0.03 * events,
                ]
            )
        return total

    for _, day in games.groupby("game_date", sort=False):
        for g in day.itertuples():
            home, away = value(g.home_team_id), value(g.away_team_id)
            if home is not None and away is not None:
                for name, edge in zip(edges, [*(home - away), 1.0], strict=True):
                    edges[name][g.game_id] = edge
        for g in day.itertuples():
            for side in ("home", "away"):
                roster = boxes.get(g.game_id, {}).get(side)
                recent[getattr(g, side + "_team_id")].append(roster)
                if roster:
                    appearances.update(roster.keys())
                    points.update(roster)
    return edges


def learn_recent(frame, cols):
    """Learn how much information is left after V4 using only older eligible games."""
    pred = frame.v4.copy()
    fits = {}
    for year, target in frame[frame.usable].groupby("year"):
        train = frame[frame.usable & (frame.year < year)]
        if len(train) < 400:
            fits[str(year)] = {"train": len(train), "weights": None}
            continue
        if train.game_date.max() >= target.game_date.min():
            raise ValueError("Training crossed target season")
        weights = fit_recent(train, cols)
        fits[str(year)] = {"train": len(train), "weights": dict(zip(cols, weights.tolist(), strict=True))}
        offset = target[cols].values @ weights
        pred.loc[target.index] = np.where(offset == 0, target.v4, expit(logit(target.v4) + offset))
    return pred, fits


def fit_recent(train, cols):
    x = train[cols].values
    base = logit(train.v4.values)
    y = train.home_win.values

    def objective(w):
        margin = base + x @ w
        return (np.logaddexp(0, margin) - y * margin).sum() + 0.5 * (w @ w), x.T @ (expit(margin) - y) + w

    result = minimize(
        objective, np.zeros(len(cols)), jac=True, bounds=[(0, 3)] * len(cols), method="L-BFGS-B"
    )
    if not result.success:
        raise ValueError("Cannot fit roster correction")
    return result.x
