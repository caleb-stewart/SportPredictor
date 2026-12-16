"""Private, append-only pregame comparisons, never used to replace the V4 forecast."""

from __future__ import annotations

import datetime as dt
import json
import re

from scripts.shadow_hockey_v4 import first_write
from services.lineup_impact import identity, proposal

WHL_TEAMS = dict(
    zip(
        [
            "Brandon",
            "Calgary",
            "Kamloops",
            "Kelowna",
            "Lethbridge",
            "Medicine Hat",
            "Moose Jaw",
            "Portland",
            "Prince Albert",
            "Prince George",
            "Red Deer",
            "Regina",
            "Saskatoon",
            "Seattle",
            "Spokane",
            "Swift Current",
            "Tri-City",
            "Wenatchee",
            "Vancouver",
            "Everett",
            "Victoria",
            "Edmonton",
            "Penticton",
        ],
        [*range(201, 218), 222, 223, 226, 227, 228, 277],
        strict=True,
    )
)


def weekly_report(text, source, now):
    if not source.startswith("https://media.chl.ca/"):
        raise ValueError("Expected official WHL weekly report")
    lines = text.splitlines()
    date = dt.datetime.strptime(lines[1].strip(), "%B %d, %Y").date()
    if date > now.date() or "WHL Weekly Report" not in lines[0]:
        raise ValueError("Unexpected report header")
    teams = {}
    active = False
    team = None
    for line in lines[2:]:
        for name, key in WHL_TEAMS.items():
            if line.startswith(name + " "):
                team = str(key)
                teams[team] = []
                active = False
        title = re.search(
            r"\b(Injury|Injuries|Returns?|Additions?|Deletions?|Suspensions?|Changes?)\s+#", line
        )
        if title:
            active = title[1] in ("Injury", "Injuries")
        player = re.search(r"#(?:\d+|tbd)\s+([^,]+),", line)
        if team and active and player:
            teams[team].append(identity(player[1]))
    if len(teams) != 23:
        raise ValueError(f"Unexpected team coverage: {len(teams)}")
    return {"source": source, "observed": now.isoformat(), "date": date.isoformat(), "teams": teams}


def load_files(folder):
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def issue(daily, dest, observation):
    league = observation["league"]
    name = f"{league}-{observation['game_id']}"
    original = dest / f"{name}.json"
    output = daily / "comparisons" / f"{name}.json"
    if not original.exists() or output.exists():
        return False
    pick = json.loads(original.read_text())
    obs = load_files(daily / "lineups" / name)
    prior = load_files(daily / "players" / league)
    reports = load_files(daily / "injuries" / league)
    now = dt.datetime.now(dt.UTC)
    report = max(
        (r for r in reports if dt.datetime.fromisoformat(r["observed"]) <= now),
        key=lambda r: r["observed"],
        default=None,
    )
    trial = proposal(pick, obs, prior, report, now)
    if not trial or dt.datetime.now(dt.UTC) >= dt.datetime.fromisoformat(pick["scheduled"]):
        return False
    output.parent.mkdir(parents=True, exist_ok=True)
    return first_write(output, trial)


def compare(daily, rows, league):
    scores = {}
    games = {r["game_id"]: r for r in rows if r["league_id"] == {"nhl": 4, "whl": 1}[league]}
    result = {"issued": 0, "pending": 0, "excluded": 0, "settled": 0, "comparisons": scores}
    for path in (daily / "comparisons").glob(f"{league}-*.json"):
        trial = json.loads(path.read_text())
        result["issued"] += 1
        game = games.get(trial["game_id"])
        if not game or not game["provider_final"] or game["provider_pending_final"]:
            result["pending"] += 1
            continue
        h, a = game["home_goal_count"], game["away_goal_count"]
        if (
            h is None
            or a is None
            or h == a
            or not game["scheduled_time_utc"]
            or dt.datetime.fromisoformat(trial["issued"])
            >= dt.datetime.fromisoformat(game["scheduled_time_utc"])
            or any(game[k] != trial[k] for k in ("game_date", "home_team_id", "away_team_id"))
        ):
            result["excluded"] += 1
            continue
        result["settled"] += 1
        p = trial["home_probability"]
        y = int(h > a)
        for key, val in p.items():
            if key == "original":
                continue
            score = scores.setdefault(
                key, {"games": 0, "correct": 0, "original_correct": 0, "brier_delta_sum": 0.0}
            )
            score["games"] += 1
            score["correct"] += int((val >= 0.5) == y)
            score["original_correct"] += int((p["original"] >= 0.5) == y)
            score["brier_delta_sum"] += (val - y) ** 2 - (p["original"] - y) ** 2
    return result
