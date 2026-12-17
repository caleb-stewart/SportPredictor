"""Prospective roster trials. Read only timestamped pregame inputs and earlier final boxes."""

import datetime as dt
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from scipy.special import expit, logit

from scripts.season_trial import same_fixture, summarize
from scripts.shadow_hockey_v4 import first_write
from services.goalie_rotation import samples
from services.player_strength import SCALES, SIGNALS, reconstruct

# Frozen on development seasons 2015-16 through 2024-25 by goalie_replay.calibrate.
NHL_COEFFICIENT = 0.23831850228015383


def confirmed(observation, trial, now):
    observed = dt.datetime.fromisoformat(observation["observed"])
    if not (
        dt.timedelta() <= now - observed <= dt.timedelta(minutes=10)
        and dt.datetime.fromisoformat(trial["issued"]) <= now < dt.datetime.fromisoformat(trial["scheduled"])
        and observation["observed"] == trial["roster_observed"]
        and dt.datetime.fromisoformat(observation["scheduled"])
        == dt.datetime.fromisoformat(trial["scheduled"])
        and all(observation[k] == trial[k] for k in ("league", "game_id", "home_team_id", "away_team_id"))
    ):
        return None
    result = {}
    for side in ("home", "away"):
        active = [p for p in observation["roster"][side] if not p["scratch"]]
        starters = [p["player"] for p in active if p["position"] == "G" and p["starter"]]
        skaters = [p["player"] for p in active if p["position"] != "G"]
        if starters != [trial["teams"][side]["starter"]] or not starters[0]:
            return None
        result[side] = (skaters, starters[0])
    return result


def earlier_boxes(daily, league, ids, now):
    boxes = {}
    digest = hashlib.sha256()
    for gid in sorted(ids):
        for kind in ("players", "history"):
            path = daily / kind / league / f"{gid}.json"
            if not path.exists():
                continue
            raw = path.read_bytes()
            row = json.loads(raw)
            if row["league"] != league or row["game_id"] != gid:
                raise ValueError("Wrong box identity")
            if dt.datetime.fromisoformat(row["retrieved"]) <= now:
                digest.update(hashlib.sha256(raw).digest())
                boxes[gid] = row
                break
    return boxes, digest.hexdigest()


def confirmed_change(games, goalies, boxes, targets):
    # Use the same rolling prior as in the historical calibration, augmented only
    # with earlier dated final boxes for games after the initial V4 freeze.
    records = dict(goalies)
    for gid, box in boxes.items():
        if gid in records:
            continue
        records[gid] = [
            {
                "playerId": p["id"],
                "gamesStarted": int(p["starter"]),
                "homeRoad": letter,
                "shotsAgainst": p["shots"],
                "saves": p["saves"],
            }
            for side, letter in (("home", "H"), ("away", "R"))
            for p in box[side]["goalies"]
            if p["shots"] > 0 or p["starter"]
        ]
    return samples(games, records, targets)


def price_goaltender(options, gid, lineup):
    if options.empty:
        return None
    change = 0.0
    for side, letter, sign in (("home", "H", 1), ("away", "R", -1)):
        match = options[
            (options.game_id == gid) & (options.side == letter) & (options.pid == lineup[side][1])
        ]
        if len(match) != 1:
            return None
        row = match.iloc[0]
        change += sign * 30 * (row.quality - row.base_rate)
    return float(change)


def issue(daily, model_dir, league, observations, history, rows, model_sha):
    folder = daily / "player-trial"
    now = dt.datetime.now(dt.UTC)
    fixtures = {r["game_id"]: r for r in rows if r["league_id"] == {"nhl": 4, "whl": 1}[league]}
    pending = {}
    for obs in observations:
        gid = obs["game_id"]
        name = f"{league}-{gid}.json"
        source = daily / "comparisons" / name
        if obs["league"] != league or not source.exists() or (folder / name).exists():
            continue
        comparison = json.loads(source.read_text())
        g = fixtures.get(gid)
        if (
            not g
            or g["provider_final"]
            or g["provider_pending_final"]
            or not g["scheduled_time_utc"]
            or g["home_goal_count"] is not None
            or g["away_goal_count"] is not None
            or g["game_date"] != comparison["game_date"]
            or not same_fixture(comparison, g)
            or comparison["model_sha256"] != model_sha
        ):
            continue
        lineup = confirmed(obs, comparison, now)
        if lineup:
            pending[gid] = (comparison, lineup, obs)
    if not pending:
        return
    model_file = Path(model_dir) / "private.joblib"
    if hashlib.sha256(model_file.read_bytes()).hexdigest() != model_sha:
        raise ValueError("Unexpected private bundle")
    bundle = joblib.load(model_file)
    targets = pd.DataFrame([fixtures[gid] for gid in pending])
    targets["game_date"] = pd.to_datetime(targets.game_date)
    targets["year"] = targets.game_date.dt.year - (targets.game_date.dt.month < 7).astype(int)
    day = targets.game_date.min()
    if targets.game_date.nunique() != 1:
        raise ValueError("Mixed target dates")
    games = pd.concat([bundle["games"], history], ignore_index=True) if not history.empty else bundle["games"]
    if games.game_date.max() >= day:
        raise ValueError("Player information crossed fixture date")
    games = games[games.game_date >= day - pd.Timedelta(days=365)]
    boxes, digest = earlier_boxes(daily, league, set(games.game_id), now)
    _, _, state = reconstruct(games, boxes)
    options = confirmed_change(games, bundle["goalies"], boxes, targets) if league == "nhl" else None
    folder.mkdir(exist_ok=True, parents=True)
    for target in targets.itertuples():
        gid = target.game_id
        trial, lineup, obs = pending[gid]
        delta = state.margin(target, lineup)
        if delta is None:
            continue
        p = trial["home_probability"]["original"]
        variants = {"v4": p, "roster": float(expit(logit(p) + delta @ SCALES))}
        change = price_goaltender(options, gid, lineup) if options is not None else None
        if change is not None:
            variants["calibrated_goalie"] = float(expit(logit(p) + NHL_COEFFICIENT * change))
        issued = dt.datetime.now(dt.UTC)
        if not confirmed(obs, trial, issued):
            continue
        output = {
            k: trial[k]
            for k in (
                "game_id",
                "league",
                "home_team_id",
                "away_team_id",
                "game_date",
                "scheduled",
                "roster_observed",
                "model_sha256",
                "input_hash",
                "source",
            )
        }
        output.update(
            version="player-1",
            issued=issued.isoformat(),
            box_digest=digest,
            boxes=len(boxes),
            probabilities=variants,
            signals=dict(zip(SIGNALS, delta.tolist(), strict=True)),
            goalie_change=change,
        )
        first_write(folder / f"{league}-{gid}.json", output)


def evaluate(daily, league, rows):
    games = {g["game_id"]: g for g in rows if g["league_id"] == {"nhl": 4, "whl": 1}[league]}
    pairs = []
    result = {"issued": 0, "pending": 0, "excluded": 0, "settled": 0}
    for path in sorted((daily / "player-trial").glob(f"{league}-*.json")):
        pick = json.loads(path.read_text())
        result["issued"] += 1
        g = games.get(pick["game_id"])
        if not g or not g["provider_final"] or g["provider_pending_final"]:
            result["pending"] += 1
            continue
        h, a = g["home_goal_count"], g["away_goal_count"]
        if (
            not g["scheduled_time_utc"]
            or not same_fixture(pick, g)
            or g["game_date"] != pick["game_date"]
            or None in (h, a)
            or h == a
            or pick["league"] != league
            or path.name != f"{league}-{g['game_id']}.json"
            or not dt.datetime.fromisoformat(pick["roster_observed"])
            <= dt.datetime.fromisoformat(pick["issued"])
            < dt.datetime.fromisoformat(pick["scheduled"])
        ):
            result["excluded"] += 1
            continue
        pairs.append(
            {"game_date": pd.Timestamp(g["game_date"]), "home_win": int(h > a), **pick["probabilities"]}
        )
    if pairs:
        frame = pd.DataFrame(pairs)
        result["settled"] = len(frame)
        result["roster"] = summarize(frame, "v4", ["roster"])
        if "calibrated_goalie" in frame:
            result["goalie"] = summarize(
                frame.dropna(subset=["calibrated_goalie"]), "v4", ["calibrated_goalie"]
            )
    return result
