"""Historical MoneyPuck.com context and schedule proxies for NHL replays."""

from collections import defaultdict
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

EVEN = ["adjusted_quality", "shot_credit", "possession", "danger"]
POWER = ["power_attack", "kill_defense", "opportunity"]
CONVERSION = ["finish", "stop"]
CLOCK = ["eastward", "westward", "body_clock", "zone_load"]
STATS = [
    "xGoals",
    "flurryScoreVenueAdjustedxGoals",
    "scoreAdjustedShotsAttempts",
    "highDangerShots",
    "scoreFlurryAdjustedTotalShotCredit",
    "goals",
]
FIELDS = [key + side for side in ("For", "Against") for key in STATS]
COLUMNS = ["gameId", "gameDate", "home_or_away", "team", "opposingTeam", "situation", "iceTime", *FIELDS]


def observations(df, games, quality):
    """Use only game IDs already verified by the original xG replay. Pair both perspectives."""
    index = games.loc[games.game_id.isin(quality)].set_index("game_id")
    df = df[df.gameId.isin(index.index)]
    if df.duplicated(["gameId", "home_or_away", "situation"]).any():
        raise ValueError("Duplicate game context")
    subsets = {}
    for side in ("HOME", "AWAY"):
        for label in ("all", "5on5", "5on4", "4on5"):
            x = (
                df[(df.home_or_away == side) & (df.situation == label)]
                .set_index("gameId")
                .reindex(index.index)
            )
            if (
                x.isna().any().any()
                or not (x.gameDate == index.game_date.dt.strftime("%Y%m%d").astype(int)).all()
            ):
                raise ValueError("Unmatched shot context")
            numbers = x[["iceTime", *FIELDS]].to_numpy()
            if not np.isfinite(numbers).all() or (numbers < 0).any():
                raise ValueError("Invalid shot data")
            subsets[side, label] = x
    home = subsets["HOME", "all"]
    for sit, opp in (("all", "all"), ("5on5", "5on5"), ("5on4", "4on5"), ("4on5", "5on4")):
        h, a = subsets["HOME", sit], subsets["AWAY", opp]
        if not (
            (h.team == home.team)
            & (h.opposingTeam == home.opposingTeam)
            & (h.team == a.opposingTeam)
            & (a.team == h.opposingTeam)
            & (a.iceTime == h.iceTime)
        ).all():
            raise ValueError("Conflicting opponents or minutes")
        for side, rival in (("For", "Against"), ("Against", "For")):
            np.testing.assert_allclose(
                h[[k + side for k in STATS]], a[[k + rival for k in STATS]], atol=0.005, rtol=0
            )
    eligible = subsets["HOME", "5on5"].iceTime.between(1200, 3900)
    for side in ("HOME", "AWAY"):
        p = subsets[side, "5on4"]
        eligible &= (p.iceTime > 0) | p.xGoalsFor.eq(0)
    rows = []
    for side in ("HOME", "AWAY"):
        e, p, k = [subsets[side, s].loc[eligible] for s in ("5on5", "5on4", "4on5")]
        if (e.iceTime <= 0).any():
            raise ValueError("Missing even-strength time")

        def margin(name, e=e):
            return (e[name + "For"] - e[name + "Against"]) * 3000 / e.iceTime

        rows.append(
            np.column_stack(
                [
                    margin(STATS[1]),
                    margin(STATS[4]),
                    margin(STATS[2]),
                    margin(STATS[3]),
                    p.xGoalsFor,
                    p.iceTime,
                    k.xGoalsAgainst,
                    k.iceTime,
                    e.goalsFor - e.xGoalsFor,
                    e.xGoalsAgainst - e.goalsAgainst,
                ]
            )
        )
    return dict(zip(index.index[eligible], np.stack(rows, axis=1), strict=True))


ZONES = {
    "New_York": (*range(1, 16), 17, 29),
    "Chicago": (16, 18, 19, 25, 30, 52),
    "Denver": (20, 21, 22, 59, 68),
    "Los_Angeles": (24, 26, 28, 54, 55),
    "Vancouver": (23,),
    "Phoenix": (27, 53),
}
CLUB = {i: z for z, teams in ZONES.items() for i in teams}


@lru_cache(maxsize=65536)
def zone(team, day):
    # Nominal home market only. Neutral sites and actual flights are unknown.
    return (
        ZoneInfo("America/" + CLUB[team]).utcoffset(day.to_pydatetime().replace(hour=12)).total_seconds()
        / 3600
    )


def travel(team, rink, day, last):
    offset = zone(rink, day)
    old, prior = last.get(team, (zone(team, day), day))
    days = (day - prior).days
    if days > 5:
        old = zone(team, day)
    delta = offset - old
    remaining = np.sign(delta) * max(0, abs(delta) - 0.75 * max(0, days - 1))
    last[team] = (offset, day)
    return np.array([max(delta, 0), max(-delta, 0), remaining, abs(delta) / (1 + days)])


def rate(state):
    total = state[:10]
    games = state[10]
    # Shrink power play xG per two minutes to 0.20 using 30 prior opportunities.
    attack = (total[4] - 0.20 * total[5] / 120) / (30 + total[5] / 120)
    defense = (0.20 * total[7] / 120 - total[6]) / (30 + total[7] / 120)
    return np.r_[
        total[:4] / (games + 8),
        attack,
        defense,
        (total[5] - total[7]) / (games + 12),
        total[8:10] / (games + 25),
    ]


def context(games, observed):
    if games.game_id.duplicated().any() or not games.game_date.is_monotonic_increasing:
        raise ValueError("Invalid game sequence")
    state = defaultdict(lambda: np.zeros(11))
    last = {}
    year = None
    rows = []
    for g in games.itertuples():
        h, a = g.home_team_id, g.away_team_id
        if year != g.year:
            for team in state:
                state[team] *= 0.4
            last.clear()
            year = g.year
        if h == a or any(t in last and last[t][1] == g.game_date for t in (h, a)):
            raise ValueError("Ambiguous schedule")
        t = travel(h, h, g.game_date, last) - travel(a, h, g.game_date, last)
        delta = rate(state[h]) - rate(state[a])
        rows.append([g.game_id, *delta, *t, delta[4] + delta[5], (delta[4] + delta[5]) * t[2]])
        if g.game_id in observed:
            for team, line in zip((h, a), observed[g.game_id], strict=True):
                state[team] *= 0.97
                state[team][:10] += line
                state[team][10] += 1
    return pd.DataFrame(
        rows, columns=["game_id", *EVEN, *POWER, *CONVERSION, *CLOCK, "special_net", "clock_special"]
    ).set_index("game_id")
