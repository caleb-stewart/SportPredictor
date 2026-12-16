"""Prospective lineup sensitivity study. Coefficients are fixed hypotheses, not fitted effects."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from html import unescape
from zoneinfo import ZoneInfo


def clean(s):
    return " ".join(
        re.findall("[a-z0-9]+", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower())
    )


def identity(s):
    parts = clean(s).split()
    return parts[0][0] + " " + " ".join(parts[1:]) if len(parts) > 1 else ""


def nhl_report(html, now):
    published = re.search(r'"datePublished"\s*:\s*"([^"]+)"', html)
    if not published:
        raise ValueError("Missing publication time")
    date = dt.datetime.fromisoformat(published[1])
    if not date.tzinfo or date > now:
        raise ValueError("Invalid publication time")
    teams = {}
    team = None
    for raw in re.findall(r"<p(?:\s[^>]*)?>(.*?)</p>", html, re.DOTALL | re.IGNORECASE):
        line = " ".join(unescape(re.sub("<[^>]+>", "", raw)).split())
        title = re.fullmatch("(.{1,35}) projected lineup", line, re.IGNORECASE)
        if title:
            team = clean(title[1])
        elif team and line.startswith("Injured:"):
            names = re.sub(r"\([^)]*\)", "", line[8:]).split(",")
            teams[team] = [identity(n) for n in names if identity(n)]
            team = None
    if not teams:
        raise ValueError("No injury sections")
    return {
        "source": "https://www.nhl.com/news/nhl-lineup-projections-2026-27-season",
        "observed": now.isoformat(),
        "date": date.astimezone(ZoneInfo("America/New_York")).date().isoformat(),
        "teams": teams,
    }


def resolve(lineups):
    """Recover removed NHL IDs only from a unique earlier team/jersey match."""
    current = lineups[-1]
    out = {}
    for side in ("home", "away"):
        ids = defaultdict(set)
        for obs in lineups:
            for p in obs["roster"][side]:
                if p.get("jersey") and p["player"]:
                    ids[p["jersey"]].add(p["player"])
        out[side] = []
        for p in current["roster"][side]:
            choices = ids[p.get("jersey")]
            pid = p["player"]
            if not pid and p["scratch"] and len(choices) == 1:
                pid = next(iter(choices))
            out[side].append({**p, "player": pid})
    return out


def team_effect(team, roster, history, injuries):
    active = [p for p in roster if not p["scratch"]]
    starters = [p["player"] for p in active if p["position"] == "G" and p["starter"]]
    if len(starters) != 1 or not starters[0] or len(history) < 5:
        return None
    skaters = [p["player"] for p in active if p["position"] != "G"]
    if not 16 <= len(skaters) <= 20 or not all(skaters) or len(set(skaters)) != len(skaters):
        return None
    starter = starters[0]
    games = Counter()
    points = Counter()
    names = defaultdict(set)
    shots = Counter()
    saves = Counter()
    starts = Counter()
    for game in history:
        for p in game["skaters"]:
            pid = p["id"]
            games[pid] += 1
            points[pid] += p["goals"] + 0.5 * p["assists"]
            names[identity(p["name"])].add(pid)
        for g in game["goalies"]:
            if 0 <= g["saves"] <= g["shots"]:
                shots[g["id"]] += g["shots"]
                saves[g["id"]] += g["saves"]
                starts[g["id"]] += int(g["starter"])

    def rate(pid):
        return (saves[pid] + 360) / (shots[pid] + 400)

    regular = [pid for pid, n in games.items() if n >= len(history) * 0.5 and pid not in skaters]
    scratched = {p["player"] for p in roster if p["scratch"] and p["player"]}
    if scratched.intersection(skaters):
        return None
    reported = {next(iter(names[k])) for k in injuries if len(names[k]) == 1}
    # Regress the missing scoring contribution to allow for replacements.
    loss = min(0.35, 0.25 * sum(points[pid] for pid in regular) / len(history))
    goalie = None
    if shots[starter] >= 30 and sum(starts.values()):
        rotation = sum(n * rate(pid) for pid, n in starts.items()) / sum(starts.values())
        goalie = max(-0.35, min(0.35, 30 * (rate(starter) - rotation)))
    return {
        "team": team,
        "starter": starter,
        "prior_shots": shots[starter],
        "goalie": goalie,
        "scratch_ids": sorted(scratched),
        "unresolved_scratches": sum(p["scratch"] and not p["player"] for p in roster),
        "absent_regulars": sorted(regular),
        "injury_matches": sorted(reported.intersection(regular)),
        "injury_returned_or_dressed": sorted(reported.intersection(skaters)),
        "missing_scoring": loss,
        "history_games": len(history),
    }


def proposal(pick, observations, history, report, now):
    start = dt.datetime.fromisoformat(pick["scheduled"])
    if not dt.datetime.fromisoformat(pick["issued"]) <= now < start:
        return None
    valid = sorted(
        [
            o
            for o in observations
            if all(pick[k] == o[k] for k in ("game_id", "league", "home_team_id", "away_team_id"))
            and dt.datetime.fromisoformat(o["scheduled"]) == start
            and dt.datetime.fromisoformat(o["observed"]) <= now
        ],
        key=lambda o: o["observed"],
    )
    if not valid or now - dt.datetime.fromisoformat(valid[-1]["observed"]) > dt.timedelta(minutes=10):
        return None
    roster = resolve(valid)
    league = pick["league"]
    info = {}
    sources = []
    if report:
        age = (dt.date.fromisoformat(pick["game_date"]) - dt.date.fromisoformat(report["date"])).days
        if dt.datetime.fromisoformat(report["observed"]) > now or not 0 <= age <= (
            7 if league == "whl" else 0
        ):
            report = None
    for side in ("home", "away"):
        team = pick[side + "_team_id"]
        prior = []
        for game in sorted(history, key=lambda g: g["game_date"], reverse=True):
            if (
                game["league"] != league
                or game["game_date"] >= pick["game_date"]
                or dt.datetime.fromisoformat(game["retrieved"]) > now
            ):
                continue
            for s in ("home", "away"):
                if game[s]["id"] == team:
                    prior.append(game[s])
                    sources.append(game["game_id"])
            if len(prior) == 12:
                break
        if not prior:
            return None
        key = clean(prior[0]["label"] or "") if league == "nhl" else str(team)
        injuries = report["teams"].get(key, []) if report else []
        value = team_effect(team, roster[side], prior, injuries)
        if not value:
            return None
        value["report_covered"] = bool(report and key in report["teams"])
        info[side] = value
    h, a = info["home"], info["away"]
    base = pick["home_probability"][pick["challenger"]]

    def adjust(margin):
        return 1 / (1 + math.exp(-(math.log(base / (1 - base)) + 0.60 * margin)))

    skater = a["missing_scoring"] - h["missing_scoring"]
    probs = {"original": base, "availability": adjust(skater)}
    if h["goalie"] is not None and a["goalie"] is not None:
        delta = h["goalie"] - a["goalie"]
        probs.update(goalie=adjust(delta), combined=adjust(skater + delta))
    return {
        k: pick[k]
        for k in (
            "league",
            "game_id",
            "game_date",
            "home_team_id",
            "away_team_id",
            "scheduled",
            "model_sha256",
            "source",
        )
    } | {
        "version": "lineup-1",
        "issued": now.isoformat(),
        "original_issued": pick["issued"],
        "roster_observed": valid[-1]["observed"],
        "teams": info,
        "prior_ids": sorted(set(sources)),
        "injury_source": report["source"] if report else None,
        "report_observed": report["observed"] if report else None,
        "home_probability": probs,
        "input_hash": hashlib.sha256(json.dumps([pick, valid, report], sort_keys=True).encode()).hexdigest(),
    }
