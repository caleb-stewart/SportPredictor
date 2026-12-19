"""Online Poisson ratings for penalties committed and drawn against earlier opponents."""
import math


def initial():
    return {"league": [[math.log(v) for v in (3., 1.5, .75, .75)] for _ in range(2)],
            "teams": {}, "year": None}


def season(state, year):
    if year != state["year"]:
        for team in state["teams"].values():
            for key in ("commit", "draw"):
                team[key] = [.5*v for v in team[key]]
        state["year"] = year


def team(state, key):
    return state["teams"].setdefault(str(key), dict(commit=[0.]*4, draw=[0.]*4, games=0))


def expected(league, offender, opponent):
    return [math.exp(b + c + d) for b, c, d in zip(league, offender["commit"], opponent["draw"], strict=True)]


def features(state, home, away):
    h, a = team(state, home), team(state, away)
    home_calls = expected(state["league"][0], h, a)
    away_calls = expected(state["league"][1], a, h)
    extra = [y-x for x, y in zip(home_calls, away_calls, strict=True)]
    ratings = [h[key][0] - a[key][0] for key in ("commit", "draw")]
    return extra + ratings, min(h["games"], a["games"]) >= 5


def advance(state, home, away, counts):
    h, a = team(state, home), team(state, away)
    for side, (offender, opponent) in enumerate(((h, a), (a, h))):
        league = state["league"][side]
        total, obstruction, contact = counts[side]
        observed = [total, obstruction, contact, total-obstruction-contact]
        if min(observed) < 0:
            raise ValueError("Invalid penalty counts")
        for k, estimate in enumerate(expected(league, offender, opponent)):
            residual = observed[k] - estimate
            league[k] += .002 * residual
            for club, key in ((offender, "commit"), (opponent, "draw")):
                club[key][k] = .98 * club[key][k] + .02 * residual
        offender["games"] += 1
