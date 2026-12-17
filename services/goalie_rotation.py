"""Forecast goalie selection using only games from earlier days."""

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from services.hockey_v4 import projected_saves

COLUMNS = [
    "share",
    "last",
    "recent",
    "rest1",
    "rest2",
    "rest3",
    "absent",
    "burden",
    "quality",
    "experience",
    "streak",
    "last_result",
]


@dataclass
class Rotation:
    starters: deque = field(default_factory=lambda: deque(maxlen=12))


def choices(team, appearances, day):
    starts = [p for d, p in reversed(team.starters) if 0 < day - d < 200]
    for pid in dict.fromkeys(starts):
        recent = [r for r in appearances[pid] if 0 < day - r[0] <= 365]
        if not recent:
            continue
        rest = day - recent[-1][0]
        shots = sum(r[1] for r in recent)
        saves = sum(r[2] for r in recent)
        weight = sum(0.9**i for i, p in enumerate(starts) if p == pid)
        # Match the V4 goalie prior and rotation weighting.
        rate = (saves - 0.90 * shots) / (400 + shots)
        streak = next((i for i, p in enumerate(starts) if p != pid), len(starts))
        yield {
            "pid": pid,
            "share": starts.count(pid) / len(starts),
            "last": int(starts[0] == pid),
            "recent": starts[:4].count(pid),
            "rest1": int(rest == 1),
            "rest2": int(rest == 2),
            "rest3": int(rest == 3),
            "absent": int(rest > 10),
            "burden": sum(r[1] for r in recent if day - r[0] <= 5),
            "quality": rate,
            "experience": shots,
            "streak": streak,
            "last_result": recent[-1][2] - 0.90 * recent[-1][1],
            "v4_weight": weight * (0.2 if rest == 1 else 1),
        }


def samples(games, records, fixtures=None):
    teams = defaultdict(Rotation)
    appearances = defaultdict(lambda: deque(maxlen=50))
    out = []
    pending = []
    previous = 0

    def flush():
        for team, player, starter, day, shots, saves in pending:
            if starter:
                team.starters.append((day, player))
            appearances[player].append((day, shots, saves))
        pending.clear()

    def snapshot(g, day, rows):
        for side, team_id in [("H", g.home_team_id), ("R", g.away_team_id)]:
            team = teams[team_id]
            options = list(choices(team, appearances, day))
            baseline = projected_saves(team, appearances, day)
            # Actual starts are labels only. An unseen goalie is a miss for both rankers.
            actual = next((r["playerId"] for r in rows if r["homeRoad"] == side and r["gamesStarted"]), None)
            for item in options:
                out.append(
                    dict(
                        item,
                        game_id=g.game_id,
                        year=g.year,
                        side=side,
                        base_rate=baseline,
                        known=actual is not None,
                        label=int(actual == item["pid"]),
                    )
                )
            pending.extend(
                (team, r["playerId"], r["gamesStarted"], day, r["shotsAgainst"], r["saves"])
                for r in rows
                if r["homeRoad"] == side
            )

    for g in games.itertuples():
        day = g.game_date.toordinal()
        if day < previous:
            raise ValueError("Unordered games")
        if day != previous:
            flush()
        previous = day
        snapshot(g, day, records.get(g.game_id, []))
    flush()
    if fixtures is not None:
        out.clear()
        for g in fixtures.itertuples():
            day = g.game_date.toordinal()
            if day <= previous:
                raise ValueError("Forecast must follow last final")
            snapshot(g, day, [])
    return pd.DataFrame(out)


def rotation_summary(data, probability):
    frame = data.copy()
    frame["prob"] = probability
    keys = ["game_id", "side"]
    grouped = frame.groupby(keys, sort=False)
    frame["prob"] /= grouped.prob.transform("sum").clip(lower=1e-10)
    frame["expected"] = frame.prob * frame.quality
    frame["original"] = frame.v4_weight * frame.quality / grouped.v4_weight.transform("sum")
    frame["announced"] = frame.label * frame.quality
    for method in ("prob", "v4_weight"):
        top = grouped[method].rank(method="first", ascending=False).eq(1)
        frame[method + "_correct"] = top & frame.label.eq(1)
        frame[method + "_pid"] = frame.pid.where(top, 0)
    summary = grouped.agg(
        expected=("expected", "sum"),
        original=("original", "sum"),
        actual=("announced", "sum"),
        listed=("label", "sum"),
        known=("known", "first"),
        baseline=("base_rate", "first"),
        model_hit=("prob_correct", "sum"),
        v4_hit=("v4_weight_correct", "sum"),
        model_pick=("prob_pid", "sum"),
        v4_pick=("v4_weight_pid", "sum"),
    )
    np.testing.assert_allclose(summary.original, summary.baseline, atol=1e-12)
    summary["actual"] = summary.actual.where(summary.listed.eq(1), summary.expected)
    return summary
