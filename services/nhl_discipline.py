"""Pregame penalty frequency estimates. No third-party runtime dependencies."""
import math
from collections import defaultdict

DECAYS = (.5**.1, .5**.025)
OBSTRUCTION = {"tripping", "hooking", "interference", "holding"}


CONTACT = {"roughing", "boarding", "elbowing", "charging", "cross-checking", "illegal-check-to-head",
           "kneeing", "checking-from-behind"}


def summarize(game, *, by_type=False):
    codes = (game["home_code"], game["away_code"])
    if not all(codes) or codes[0] == codes[1]:
        raise ValueError("Missing team code")
    moments = defaultdict(list)
    seen = set()
    for period in game["penalties"]:
        number = period["periodDescriptor"]["number"]
        if number > 3:
            continue
        if number in seen or period["periodDescriptor"]["periodType"] != "REG":
            raise ValueError("Ambiguous period")
        seen.add(number)
        for event in period["penalties"]:
            if event["duration"] == 2:
                side = codes.index(event["teamAbbrev"]["default"])
                moments[number, event["timeInPeriod"]].append((side, event))
    if seen != {1, 2, 3}:
        raise ValueError("Incomplete period list")
    counts = [[0, 0, 0], [0, 0, 0]]
    for events in moments.values():
        if len({side for side, _ in events}) != 1:
            continue
        for side, event in events:
            counts[side][0] += 1
            counts[side][1] += event["descKey"] in OBSTRUCTION
            counts[side][2] += (event["descKey"] in CONTACT if by_type else bool(event.get("drawnBy")))
    return counts


def new():
    return {"games": 0, "weights": [0., 0.], "values": [[0.]*6 for _ in DECAYS]}


def update(team, own, opponent):
    team["games"] += 1
    for i, decay in enumerate(DECAYS):
        team["weights"][i] = team["weights"][i] * decay + 1
        team["values"][i] = [decay*v + n for v, n in zip(team["values"][i], own + opponent, strict=True)]


def offseason(team):
    team["weights"] = [v*.5 for v in team["weights"]]
    team["values"] = [[v*.5 for v in row] for row in team["values"]]


def features(home, away):
    def rates(team):
        return [v / max(1, w) for row, w in zip(team["values"], team["weights"], strict=True) for v in row]
    return [a-b for a, b in zip(rates(home), rates(away), strict=True)]


def probability(spec, row, base):
    if not 0 < base < 1 or not spec["through"] < row["game_date"]:
        raise ValueError("Invalid pregame forecast")
    h, a = [spec["teams"][str(row[s+"_team_id"])] for s in ("home", "away")]
    if min(h["games"], a["games"]) < 5:
        return base
    shift = sum(v*w for v, w in zip(features(h, a), spec["weights"], strict=True))
    return 1 / (1 + math.exp(-(math.log(base/(1-base)) + shift)))
