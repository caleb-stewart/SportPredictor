"""Save independent, timestamped pregame estimates. Publish only the V4 preview."""

import argparse
import datetime as dt
import gzip
import hashlib
import json
import logging
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from scripts.archive_hockey_v4 import atomic
from scripts.export_final_replays import EXPERIMENT, FREEZE, LEAGUES, TRUSTED, checked, optional_history
from scripts.goal_replay import design, matchups, win_probability
from scripts.shadow_hockey_v4 import first_write, upcoming
from scripts.v4_daily import prior_results
from services.hockey_season import season_features
from services.hockey_v4 import features
from services.online_hockey import MEMBERS, likelihood_state, likelihood_weights
from services.schedule_strength import adjusted

SPEC = "bb909fa68a6886b00fd3d6bbbb7e3f708ecbe33794def17f630b6bbf5664a8bd"
END = dt.date(2027, 7, 1)


def eligible(rows, league, now):
    """Offer at most the next game per team, never leap over unresolved results."""
    eligible_games = []
    league_id, _ = LEAGUES[league]
    zone = ZoneInfo("America/New_York" if league == "nhl" else "America/Vancouver")
    days = sorted({r["game_date"] for r in rows if r["league_id"] == league_id})
    for date in days:
        day = dt.date.fromisoformat(date)
        if not FREEZE < day < END or not now.date() - dt.timedelta(days=1) <= day <= now.date() + dt.timedelta(days=2):
            continue
        candidates = upcoming([r for r in rows if r["game_date"] == date], league, now, day - dt.timedelta(days=1))
        if candidates.empty:
            continue
        _, missing = prior_results(rows, league, FREEZE, day)
        blocked = {r[k] for r in rows if r["league_id"] == league_id and r["game_id"] in missing
                   and (day - dt.date.fromisoformat(r["game_date"])).days <= 2
                   for k in ("home_team_id", "away_team_id")}
        valid = [not blocked.intersection((r.home_team_id, r.away_team_id))
                 and dt.datetime.fromisoformat(r.scheduled_time_utc).astimezone(zone).date() == day
                 and dt.datetime.fromisoformat(r.scheduled_time_utc) <= now + dt.timedelta(hours=36)
                 for r in candidates.itertuples()]
        if any(valid):
            eligible_games.append((day, candidates.loc[valid].copy()))
    return eligible_games


def linear(frame, model):
    return expit(model["intercept"] + sum(w * frame[k] for k, w in model["weights"].items()))


def nhl_components(inputs, games, fixtures, spec):
    frame = (inputs.join(adjusted(games, fixtures)).join(season_features(games, fixtures))
             .join(matchups(games, fixtures)))
    frame["season"] = linear(frame, spec["season"])
    frame["linked"] = linear(frame, spec["linked"])
    goal = spec["poisson"]
    rates = [np.exp(design(frame, goal["columns"], side) @ goal["weights"] + goal["intercept"])
             for side in ("home", "away")]
    frame["poisson"] = win_probability(*rates)
    return frame


def compare_nhl(inputs, games, history, fixtures, spec):
    frame = nhl_components(inputs, games, fixtures, spec)
    state = spec["initial"]
    if not history.empty:
        previous = history.set_index("game_id")[["game_date", "home_win"]].join(frame[MEMBERS])
        state = likelihood_state(previous, state)
    weights = likelihood_weights(state, fixtures.game_date.min())
    forecast = frame.loc[fixtures.game_id, MEMBERS].copy()
    forecast["likelihood"] = forecast[MEMBERS].values @ weights
    if not ((forecast > 0) & (forecast < 1)).all().all():
        raise ValueError("Invalid estimate")
    return forecast, dict(zip(MEMBERS, weights.tolist(), strict=True))


def preview_inputs(root, daily, rows, league, day, fixtures, *, asof=None):
    model = root / "models" / EXPERIMENT / league / "private.joblib"
    checked(model.read_bytes(), TRUSTED[league])
    bundle = joblib.load(model)
    history, _ = prior_results(rows, league, FREEZE, day)
    quality, goalies = {}, {}
    games = bundle["games"]
    if not history.empty:
        games = pd.concat([games, history], ignore_index=True)
        if league == "nhl":
            quality, goalies = optional_history(daily, history, asof=asof)
    if games.game_date.max().date() >= day or bundle["through"] != str(FREEZE):
        raise ValueError("Training or feature overlap")
    frame = features(games, league, {**bundle["quality"], **quality}, {**bundle["goalies"], **goalies}, fixtures)
    ids = [] if history.empty else history.game_id.tolist()
    frame = frame.loc[ids + fixtures.game_id.tolist()].copy()
    name = bundle["challenger"]
    frame["v4"] = bundle["models"][name].predict_proba(frame[bundle["columns"][name]])[:, 1]
    return frame, games, history


def estimates(root, daily, rows, league, day, fixtures, spec):
    frame, games, history = preview_inputs(root, daily, rows, league, day, fixtures)
    outputs, weights = frame.loc[fixtures.game_id, ["v4"]], {}
    if league == "nhl":
        try:
            outputs, weights = compare_nhl(frame, games, history, fixtures, spec)
        except (ValueError, KeyError, ArithmeticError):
            # A failed private comparison cannot invalidate an otherwise valid V4 pick.
            logging.exception("NHL comparison unavailable for %s", day)
    return outputs, weights, str(games.game_date.max().date())


def aligned(pick, game):
    start = dt.datetime.fromisoformat(game["scheduled_time_utc"])
    return (
        all(pick[k] == game[k] for k in ("game_id", "league_id", "home_team_id", "away_team_id", "game_date"))
        and dt.datetime.fromisoformat(pick["scheduled_time_utc"]) == start
        and dt.datetime.fromisoformat(pick["issued"]) < start
        and str(FREEZE) <= pick["features_through"] < game["game_date"]
    )


def review(folder, rows):
    # Grade only the two estimates from the same first, immutable pregame record.
    counts = {"games": 0, "v4": 0, "likelihood": 0, "changed": 0}
    brier = {"v4": 0.0, "likelihood": 0.0}
    for r in rows:
        file = folder / f"nhl-{r['game_id']}.json"
        if (r["league_id"] != 4 or not r["provider_final"] or r["provider_pending_final"]
                or r["home_goal_count"] is None or r["away_goal_count"] is None
                or r["home_goal_count"] == r["away_goal_count"] or not r["scheduled_time_utc"] or not file.exists()):
            continue
        pick = json.loads(file.read_bytes())
        if (not aligned(pick, r) or pick["spec"] != SPEC or pick["model"] != TRUSTED["nhl"]
                or "likelihood" not in pick["probabilities"]):
            continue
        home = r["home_goal_count"] > r["away_goal_count"]
        sides = [pick["probabilities"][method] >= 0.5 for method in ("v4", "likelihood")]
        counts["games"] += 1
        counts["v4"] += int(sides[0] == home)
        counts["likelihood"] += int(sides[1] == home)
        counts["changed"] += int(sides[0] != sides[1])
        for method in brier:
            brier[method] += (pick["probabilities"][method] - home) ** 2
    counts["brier"] = {k: v / counts["games"] for k, v in brier.items()} if counts["games"] else {}
    return counts


def run(root, folder, output, spec_path):
    daily = root / "daily" / EXPERIMENT
    latest = json.loads((daily / "latest.json").read_bytes())
    digest = latest["schedule"]
    raw = gzip.decompress((daily / "schedules" / f"{digest}.json.gz").read_bytes())
    rows = json.loads(checked(raw, digest))
    now = dt.datetime.now(dt.UTC)
    if not 0 <= (now - dt.datetime.fromisoformat(latest["asof"])).total_seconds() <= 1800:
        raise ValueError("Stale schedule snapshot")
    spec = json.loads(checked(spec_path.read_bytes(), SPEC))
    folder.mkdir(parents=True, exist_ok=True)
    payload = {code: {} for code in LEAGUES}
    for code in LEAGUES:
        for day, fixtures in eligible(rows, code, now):
            paths = {gid: folder / f"{code}-{gid}.json" for gid in fixtures.game_id}
            if any(not file.exists() for file in paths.values()):
                forecasts, weights, through = estimates(root, daily, rows, code, day, fixtures, spec)
                for game in fixtures.itertuples():
                    issued = dt.datetime.now(dt.UTC)
                    if issued >= dt.datetime.fromisoformat(game.scheduled_time_utc):
                        continue
                    first_write(paths[game.game_id], {
                        "game_id": game.game_id, "league_id": game.league_id, "game_date": str(day),
                        "home_team_id": game.home_team_id, "away_team_id": game.away_team_id,
                        "issued": issued.isoformat(), "features_through": through,
                        "scheduled_time_utc": game.scheduled_time_utc, "snapshot": digest,
                        "model": TRUSTED[code], "spec": SPEC if code == "nhl" else None,
                        "probabilities": forecasts.loc[game.game_id].to_dict(), "weights": weights,
                    })
            for r in rows:
                if r["league_id"] != LEAGUES[code][0] or r["game_id"] not in paths:
                    continue
                path = paths[r["game_id"]]
                if not path.exists():
                    continue
                pick = json.loads(path.read_bytes())
                if not aligned(pick, r) or pick["model"] != TRUSTED[code]:
                    continue
                payload[code][str(r["game_id"])] = {
                    **{k: pick[k] for k in ("home_team_id", "away_team_id", "game_date", "issued",
                                           "features_through", "scheduled_time_utc")},
                    "home_probability": pick["probabilities"]["v4"],
                }
    report = review(folder, rows)
    atomic(folder / "latest.json", json.dumps(report, allow_nan=False).encode())
    atomic(output, json.dumps({"version": "v4-20261214", **payload}, sort_keys=True, allow_nan=False).encode())
    print("Eligible previews", {k: len(v) for k, v in payload.items()}, "NHL comparison", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "folder", "output", "spec"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.root, args.folder, args.output, args.spec)
