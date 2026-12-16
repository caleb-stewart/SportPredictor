"""Private, append-only pregame comparisons, never used to replace the V4 forecast."""

from __future__ import annotations

import datetime as dt
import json
import re

from scripts.shadow_hockey_v4 import first_write
from scripts.v4_review import matches_original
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
    if len(lines) < 2:
        raise ValueError("Missing report header")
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


def current_report(daily, league, day, now):
    reports = load_files(daily / "injuries" / league)
    max_age = 7 if league == "whl" else 0
    return max(
        (
            r
            for r in reports
            if dt.datetime.fromisoformat(r["observed"]) <= now
            and 0 <= (day - dt.date.fromisoformat(r["date"])).days <= max_age
        ),
        key=lambda r: (r["date"], r["observed"]),
        default=None,
    )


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
    now = dt.datetime.now(dt.UTC)
    report = current_report(daily, league, dt.date.fromisoformat(pick["game_date"]), now)
    trial = proposal(pick, obs, prior, report, now)
    if not trial or dt.datetime.now(dt.UTC) >= dt.datetime.fromisoformat(pick["scheduled"]):
        return False
    output.parent.mkdir(parents=True, exist_ok=True)
    return first_write(output, trial)


def compare(daily, rows, league, *, eligible=None, dest=None, model_sha=None):
    scores = {}
    games = {r["game_id"]: r for r in rows if r["league_id"] == {"nhl": 4, "whl": 1}[league]}
    result = {"issued": 0, "pending": 0, "excluded": 0, "settled": 0, "comparisons": scores}
    audit = result["starter_checks"] = {"matched": 0, "changed": 0, "unknown": 0}
    for path in sorted((daily / "comparisons").glob(f"{league}-*.json")):
        trial = json.loads(path.read_text())
        result["issued"] += 1
        if trial["league"] != league or path.name != f"{league}-{trial['game_id']}.json":
            result["excluded"] += 1
            continue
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
        # Keep late substitutions in the study to measure real pregame performance.
        box = daily / "players" / league / f"{trial['game_id']}.json"
        data = json.loads(box.read_text()) if box.exists() else None
        for side in ("home", "away"):
            expected = trial["teams"][side]
            actual = []
            if data and data["game_date"] == trial["game_date"] and data[side]["id"] == expected["team"]:
                actual = [g["id"] for g in data[side]["goalies"] if g["starter"]]
            if len(actual) == 1:
                audit["matched" if actual[0] == expected["starter"] else "changed"] += 1
            else:
                audit["unknown"] += 1
        p = trial["home_probability"]
        y = int(h > a)
        if eligible is not None and "combined" in p:
            if matches_original(trial, dest / path.name, model_sha):
                eligible[trial["game_id"]] = {
                    "game_id": trial["game_id"],
                    "scheduled": trial["scheduled"],
                    "issued": trial["issued"],
                    "input_hash": trial["input_hash"],
                    "home_probability": p,
                    "home_win": y,
                }
            else:
                result["unmatched_original"] = result.get("unmatched_original", 0) + 1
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


def refresh_nhl(daily, day, now, cooldowns, warnings):
    """Refresh the NHL.com article at most once per six-hour UTC window."""
    import time

    import httpx

    from scripts.v4_feed import retry_time
    from services.lineup_impact import nhl_report

    folder = daily / "injuries" / "nhl"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{now:%Y%m%d}-{now.hour // 6}.json"
    if path.exists() or cooldowns.get("nhl", 0) > time.time() or cooldowns.get("article", 0) > time.time():
        return
    if any(
        dt.datetime.fromisoformat(r["observed"]) > now - dt.timedelta(hours=4) and r["date"] == str(day)
        for r in load_files(folder)
    ):
        return
    try:
        response = httpx.get("https://www.nhl.com/news/nhl-lineup-projections-2026-27-season", timeout=12)
        response.raise_for_status()
        result = nhl_report(response.text, dt.datetime.now(dt.UTC))
        first_write(path, result)
    except (httpx.HTTPError, ValueError, AttributeError, TypeError) as exc:
        cooldowns["article"] = time.time() + 21600
        if isinstance(exc, httpx.HTTPStatusError):
            cooldowns["article"] = max(cooldowns["article"], retry_time(exc.response))
            if exc.response.status_code in (401, 403):
                cooldowns["article"] = max(cooldowns["article"], time.time() + 86400)
        warnings.append(["nhl-report", type(exc).__name__])


def store_players(daily, records):
    for game in records:
        folder = daily / "players" / game["league"]
        folder.mkdir(parents=True, exist_ok=True)
        first_write(folder / f"{game['game_id']}.json", game)
