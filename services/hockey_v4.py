"""V4 research features. All measurements enter state after their game date."""

from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def shot_quality(path, games):
    """Use only matched home/away pairs from MoneyPuck.com's team download."""
    columns = [
        "gameId",
        "gameDate",
        "team",
        "opposingTeam",
        "home_or_away",
        "situation",
        "xGoalsFor",
        "xGoalsAgainst",
        "goalsFor",
        "goalsAgainst",
    ]
    frame = pd.read_csv(path, usecols=columns)
    frame = frame[frame.gameId.isin(games.game_id) & frame.situation.isin(["all", "5on5"])]
    frame = frame.drop_duplicates(["gameId", "home_or_away", "situation"], keep=False)
    index = frame.set_index(["gameId", "home_or_away", "situation"]).to_dict("index")
    data = {}
    for game in games.itertuples():
        deltas = []
        for situation in ("all", "5on5"):
            h, a = (index.get((game.game_id, s, situation)) for s in ("HOME", "AWAY"))
            if (
                not h
                or not a
                or not (
                    h["gameDate"] == a["gameDate"] == int(game.game_date.strftime("%Y%m%d"))
                    and h["team"] == a["opposingTeam"]
                    and a["team"] == h["opposingTeam"]
                    and h["goalsFor"] == a["goalsAgainst"]
                    and h["goalsAgainst"] == a["goalsFor"]
                    and abs(h["xGoalsFor"] - a["xGoalsAgainst"]) < 0.002
                    and abs(h["xGoalsAgainst"] - a["xGoalsFor"]) < 0.002
                    and min(h["xGoalsFor"], a["xGoalsFor"]) >= 0
                )
            ):
                break
            if situation == "all":
                credits = (game.home_goal_count - h["goalsFor"], game.away_goal_count - a["goalsFor"])
                if credits != (0, 0) and not (h["goalsFor"] == a["goalsFor"] and credits in [(0, 1), (1, 0)]):
                    break
            deltas.append(h["xGoalsFor"] - a["xGoalsFor"])
        if len(deltas) == 2:
            data[game.game_id] = np.array(deltas)
    return data


def goalie_history(directory, games):
    """Exclude entire inconsistent games while preserving raw provider records."""
    records = defaultdict(list)
    for year in sorted(set(games.year)):
        with gzip.open(directory / f"goalies-{year}.json.gz", "rt") as f:
            for row in json.load(f):
                records[row["gameId"]].append(row)
    return validated_goalies(records, games)


def validated_goalies(records, games):
    result = {}
    for game in games.itertuples():
        rows = records.get(game.game_id, [])
        if not rows or any(
            r["gameDate"] != game.game_date.date().isoformat()
            or r["shotsAgainst"] != r["saves"] + r["goalsAgainst"]
            or min(r["goalsAgainst"], r["saves"]) < 0
            for r in rows
        ):
            continue
        if len({r["playerId"] for r in rows}) != len(rows):
            continue
        if Counter(r["homeRoad"] for r in rows if r["gamesStarted"]) != Counter(H=1, R=1):
            continue
        if any(
            sum(r["shotsAgainst"] for r in rows if r["homeRoad"] == side) > shots
            for side, shots in (("H", game.away_shots_on_goal_total), ("R", game.home_shots_on_goal_total))
        ):
            continue
        result[game.game_id] = rows
    return result


@dataclass
class Team:
    rating: np.ndarray = field(default_factory=lambda: np.zeros(3))
    special: np.ndarray = field(default_factory=lambda: np.zeros(2))
    fast: np.ndarray = field(default_factory=lambda: np.zeros(2))
    xg: np.ndarray = field(default_factory=lambda: np.zeros(2))
    dates: deque = field(default_factory=lambda: deque(maxlen=6))
    starters: deque = field(default_factory=lambda: deque(maxlen=12))

    def schedule(self, day):
        rest = min(day - self.dates[-1], 5) if self.dates else 5
        return np.array([rest, int(rest == 1), sum(day - d <= 5 for d in list(self.dates)[-4:])], float)


def projected_saves(team, appearances, day):
    # Prior starts approximate the likely rotation. A back-to-back reduces
    # the previous starter's weight. Shrink noisy save rates toward 90%.
    weights = Counter()
    for i, (date, player) in enumerate(reversed(team.starters)):
        if day - date < 200:
            weights[player] += 0.9**i
    total = estimate = 0.0
    for player, weight in weights.items():
        recent = [r for r in appearances[player] if 0 < day - r[0] <= 365]
        if not recent:
            continue
        if day - recent[-1][0] == 1:
            weight *= 0.20
        shots = sum(r[1] for r in recent)
        saves = sum(r[2] for r in recent)
        estimate += weight * (saves - 0.90 * shots) / (400 + shots)
        total += weight
    return estimate / total if total else 0.0


BASE = ["elo", "goals", "shots", "rest", "back_to_back", "schedule"]
FORM = ["recent_goals", "recent_shots"]
XG = ["xg_all", "xg_even"]
NET = ["projected_save"]
SPECIAL = ["power_play_edge", "faceoff_edge"]


def features(games, league, quality=None, goalies=None, fixtures=None):
    """Replay verified finals and optionally score fixtures from one frozen state."""
    quality = quality or {}
    goalies = goalies or {}
    states = defaultdict(Team)
    appearances = defaultdict(lambda: deque(maxlen=50))
    rows = []
    season = None
    previous_day = 0
    pending = []

    def snapshot(game, day):
        h, a = states[game.home_team_id], states[game.away_team_id]
        rating = h.rating - a.rating
        net = projected_saves(h, appearances, day) - projected_saves(a, appearances, day)
        rows.append(
            [
                game.game_id,
                *rating,
                *(h.schedule(day) - a.schedule(day)),
                *(h.fast - a.fast),
                *(h.xg - a.xg),
                net,
                *(h.special - a.special),
            ]
        )
        return h, a, rating

    def flush():
        for player, values in pending:
            appearances[player].append(values)
        pending.clear()

    for game in games.itertuples():
        day = game.game_date.toordinal()
        if day < previous_day:
            raise ValueError("Finals must be ordered by date")
        if day != previous_day:
            flush()
        previous_day = day
        if season != game.year:
            for state in states.values():
                state.rating *= 0.5
                state.fast *= 0.15 if league == "whl" else 0.5
                state.xg *= 0.5
                state.special *= 0.15
            season = game.year
        h, a, rating = snapshot(game, day)
        if any(t.dates and t.dates[-1] >= day for t in (h, a)) or h is a:
            raise ValueError("Ambiguous team or game order")
        expected = 1 / (1 + 10 ** (-(rating[0] + 35) / 400))
        gd = max(-4, min(4, game.home_goal_count - game.away_goal_count))
        sd = max(-22, min(22, game.home_shots_on_goal_total - game.away_shots_on_goal_total))
        margin = np.array([gd - 0.25, sd - 1.5])
        delta = np.array(
            [20 * (game.home_win - expected), 0.035 * (gd - 0.25 - rating[1]), 0.055 * (sd - 1.5 - rating[2])]
        )
        fast = 0.10 * (margin - (h.fast - a.fast))
        xg = (
            0.055 * (quality[game.game_id] - np.array([0.20, 0.12]) - (h.xg - a.xg))
            if game.game_id in quality
            else 0.0
        )
        if league == "whl":
            edge = np.array(
                [
                    game.home_power_play_percentage - game.away_power_play_percentage,
                    game.home_faceoff_win_percentage - game.away_faceoff_win_percentage,
                ]
            )
            if np.isfinite(edge).all():
                change = 0.04 * (edge - (h.special - a.special))
                h.special += change
                a.special -= change
        for team, sign in ((h, 1), (a, -1)):
            team.rating += sign * delta
            team.fast += sign * fast
            team.xg += sign * xg
            team.dates.append(day)
        for r in goalies.get(game.game_id, []):
            player = r["playerId"]
            if r["gamesStarted"]:
                (h if r["homeRoad"] == "H" else a).starters.append((day, player))
            pending.append((player, (day, r["shotsAgainst"], r["saves"])))
    flush()
    if fixtures is not None:
        for game in fixtures.itertuples():
            day = game.game_date.toordinal()
            if day <= previous_day or game.year != season:
                raise ValueError("Upcoming fixtures must follow the snapshot in the same season")
            snapshot(game, day)
    return pd.DataFrame(rows, columns=["game_id", *BASE, *FORM, *XG, *NET, *SPECIAL]).set_index(
        "game_id", verify_integrity=True
    )
