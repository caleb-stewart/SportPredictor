"""Prepare prior-only inputs for the private 14-member NHL trial."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit

from scripts import nhl_evidence_audit as evidence, nhl_forward_extension as prior
from scripts import nhl_home_special_teams as power, nhl_latent_strength as latent
from scripts import nhl_possession as events, nhl_shot_context as shots
from scripts import nhl_discipline_feed as discipline
from scripts import nhl_starter_projection as goalie, rating_lab
from scripts.nhl_consensus import IDENTITY, save
from scripts.nhl_ice_time import evaluate
from services.elo_paths import paths, POINT, SLOW_K
from services.hockey_v4 import features, shot_quality
from services.nhl_situations import COLUMNS, context, observations

LAST = "2026-12-18"
COLS = ["year", "game_date", "home_team_id", "away_team_id"]
RATINGS = ["replace_slow_win", "slow_credit"]
OFFSETS = ["style", "weighted", "discipline", "quality", "overall"]


def upcoming(rows, day):
    items = [r for r in rows if r["game_date"] == day]
    if any(r["league_id"] != 4 or r["provider_final"] or r["provider_pending_final"]
           or r["status"] not in ("Scheduled", "Pre-game") or not r["scheduled_time_utc"]
           or any(r[s+"_goal_count"] is not None for s in ("home", "away")) for r in items):
        raise ValueError("Need a clean upcoming slate")
    upcoming = pd.DataFrame(items, columns=IDENTITY)
    if (not "2026-12-20" <= day < "2027-07-01" or upcoming.empty or upcoming.isna().any().any()
            or upcoming.game_id.duplicated().any() or not (upcoming.game_id // 10000 == 202602).all()
            or pd.concat([upcoming.home_team_id, upcoming.away_team_id]).duplicated().any()):
        raise ValueError("Invalid NHL slate")
    upcoming["game_date"] = pd.to_datetime(upcoming.game_date)
    upcoming["year"] = 2026
    return upcoming


def build_frame(root, rows, day):
    fixtures = upcoming(rows, day)
    recent, missing = prior.prior_results(rows, "nhl", prior.FREEZE, dt.date.fromisoformat(day))
    if missing or recent.empty:
        raise ValueError("Unverified prior game")
    old = power.sources(root)
    bridge = old[old.game_date.gt(str(prior.FREEZE))]
    observed = recent.set_index("game_id")
    pd.testing.assert_frame_equal(bridge[COLS + ["home_win"]].sort_index(),
                                  observed[observed.game_date.le(LAST)][COLS + ["home_win"]].sort_index(),
                                  check_dtype=False)
    more = observed[observed.game_date.gt(LAST)].copy()
    if not more.ending.isin(["REG", "OT", "SO"]).all():
        raise ValueError("Missing final period")
    more["period_ending"] = more.ending
    for side in ("home", "away"):
        more[side+"_team"] = more[side+"_code"]
        more[side+"_score"] = more[side+"_goal_count"]
    more["winning_team"] = more.home_team.where(more.home_win.eq(1), more.away_team)
    frame = pd.concat([old, more, fixtures.set_index("game_id")], verify_integrity=True)
    # The neutral base extracts the fitted log-odds shifts. New labels are
    # never used for training, and upcoming games have no score or winner.
    frame.loc[frame.game_date.gt(LAST), "likelihood"] = .5
    return frame, recent, fixtures


def rating_data(root, recent, fixtures, extra):
    bundle = joblib.load(prior.checked(root/"models/20261214/nhl/private.joblib", prior.TRUSTED["nhl"]))
    games = pd.concat([bundle["games"], recent], ignore_index=True)
    files = [(prior.checked(root/"snapshots/2026-12-14/moneypuck.csv.gz", prior.ORIGINAL), bundle["games"]),
             (prior.checked(root/"research/extension-01/teams.csv.gz", prior.TEAMS),
              recent[recent.game_date.le(LAST)])]
    if "teams" in extra:
        files.append((extra["teams"], recent[recent.game_date.gt(LAST)]))
    quality, observed, boxes = {}, {}, {}
    for file, subset in files:
        data = pd.read_csv(file, usecols=COLUMNS)
        q = shot_quality(file, subset)
        if file == extra.get("teams"):
            for side in ("home", "away"):
                code = subset.set_index("game_id")[side+"_code"]
                selected = data[data.home_or_away.eq(side.upper()) & data.gameId.isin(q)]
                if selected.team.replace(shots.ALIASES).ne(selected.gameId.map(code)).any():
                    raise ValueError("Mismatched team ID")
        verified = observations(data, subset, q)
        quality.update(q)
        observed.update(verified)
        boxes.update(power.power_boxes(data, verified))
    x = features(games, "nhl", quality, bundle["goalies"], fixtures)
    x["slow_win"] = POINT * paths(games, {"slow_win": (SLOW_K, .5)}, fixtures).slow_win
    all_games = pd.concat([games, fixtures], ignore_index=True)
    x = x.join(context(all_games, observed)).join(all_games.set_index("game_id")[["year", "home_win"]])
    return x, boxes, all_games, observed, quality


def fit_ratings(x):
    test = x[x.year == 2026]
    out = pd.DataFrame(index=test.index)
    for key, cols in zip(RATINGS, [rating_lab.variants("nhl")[RATINGS[0]],
                                  prior.nhl_situations.plans()[RATINGS[1]]], strict=True):
        out[key] = rating_lab.fit_predict(key, x[x.year < 2026], test, cols)
    return out


def team_data(root, recent, fixtures, extra):
    x, boxes, *_ = rating_data(root, recent, fixtures, extra)
    return fit_ratings(x), boxes


def shot_data(root, frame, extra):
    past = frame[frame.game_date.le(LAST)]
    history, _ = events.boxes(root, past)
    more = frame[frame.game_date.gt(LAST) & frame.home_win.notna()]
    if "events" in extra and not more.empty:
        data = pd.read_parquet(extra["events"], columns=events.FIELDS)
        x, _ = events.audit(data, more)
        if len(x):
            history = pd.concat([history, events.summarize(x)], verify_integrity=True)
    parts = {}
    def collect(x, value):
        parts.setdefault("players", []).append(goalie.contributions(x, value))
        parts.setdefault("quality", []).append(latent.totals(x, value))
        return shots.summarize(x, value)

    extension = None
    if "shots" in extra:
        raw = pd.read_parquet(extra["shots"])
        extension = raw[raw.game_id.isin(more.index)]
    style, _ = shots.boxes(root, frame, collect, goalie.PLAYERS, extension=extension)
    players, chances = [pd.concat(parts[k], verify_integrity=True) for k in ("players", "quality")]
    return style, history, players, chances


def shifts(root, frame, power_boxes, extra, *, queries=None):
    style, history, players, chances = shot_data(root, frame, extra)
    supplied = []
    if "discipline" in extra:
        try:
            completed = frame[frame.year.eq(2026) & frame.home_win.notna()]
            table = pd.read_parquet(extra["discipline"])
            augmented = discipline.supplement(history, table, completed)
            supplied = augmented.index.difference(history.index).tolist()
            if supplied:
                history = augmented
        except (OSError, ValueError, KeyError, TypeError) as error:
            print("Keeping original event history",type(error).__name__,flush=True)
    dates = None
    if queries is not None:
        dates = queries["fixture_date"].to_dict()
        frame = pd.concat([frame, queries], verify_integrity=True).sort_values("game_date", kind="stable")
    out = frame[prior.KEYS].copy()
    for key, data in (("style", style), ("discipline", history)):
        inputs, ready = shots.histories(frame, data, (key,))
        evaluate(out, {key:inputs[key]}, ready)
    _, projected, ready, *_ = goalie.goalie_forecasts(frame, players, fixture_dates=dates)
    evaluate(out, {"weighted": projected[:, :1]}, ready)
    slow, _, ready = latent.design(frame, chances, .0004)
    fast, _, _ = latent.design(frame, chances, .0025)
    evaluate(out, {"quality": np.hstack([slow[:, 0], fast[:, 0]])}, ready)
    inputs, ready = power.design(frame, power_boxes)
    evaluate(out, {"overall": inputs["overall"]}, ready)
    coverage = {}
    more = frame[frame.game_date.gt(LAST) & frame.home_win.notna()]
    for name, ids in [("teams", list(power_boxes)), ("shots", style.index), ("events", history.index)]:
        seen = frame.loc[frame.index.intersection(ids), "game_date"]
        coverage[name] = dict(through=str(seen.max().date()), missing=more.index.difference(ids).tolist())
    if "discipline" in extra:
        coverage["events"]["supplemented"] = supplied
    return out[OFFSETS], coverage


def prepare(root, rows, day, extra):
    frame, recent, fixtures = build_frame(root, rows, day)
    rates, boxes = team_data(root, recent, fixtures, extra)
    prior.check_prior(frame, rates, RATINGS)
    offsets, coverage = shifts(root, frame, boxes, extra)
    expected = frame.join(evidence.load(root)[["quality", "overall"]])
    all_pinned = expected[expected.game_date.le(LAST)]
    for keys, result in [(RATINGS, rates), (OFFSETS, offsets)]:
        idx = all_pinned.index.intersection(result.index)
        np.testing.assert_allclose(result.loc[idx, keys], expected.loc[idx, keys], atol=1e-10, rtol=0)
        print("Reproduced", len(idx), keys, flush=True)
    values = rates.join(logit(offsets)).loc[fixtures.game_id]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Nonfinite projections")
    return values, coverage, str(recent.game_date.max().date())


def run(root, day, raw, dest):
    rows = json.loads(raw)
    folder = root/"research/expanded"
    extra, hashes = {}, {}
    contexts = sorted((root/"daily/20261214").glob("situations-????-??-??.csv.gz"))
    if contexts:
        extra["teams"] = contexts[-1]
        hashes["teams"] = hashlib.sha256(contexts[-1].read_bytes()).hexdigest()
    for key in ("shots", "events"):
        files = sorted((folder/key).glob("????-??-??.json"))
        if files:
            info = json.loads(files[-1].read_bytes())
            hashes[key] = info["digest"]
            extra[key] = prior.checked(files[-1].parent/info["file"], info["digest"])
    additional = sorted((folder/"discipline").glob("????-??-??.json"))
    if additional:
        try:
            info = json.loads(additional[-1].read_bytes())
            path = folder/"discipline"/(info["digest"]+".parquet")
            if (path.name != info["file"] or path.parent != folder/"discipline"
                    or info["source"] != discipline.URL or info["through"] >= day):
                raise ValueError("Invalid discipline source")
            extra["discipline"] = prior.checked(path,info["digest"])
            hashes["discipline"] = info["digest"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            print("Discipline file skipped",type(error).__name__,flush=True)
    values, coverage, through = prepare(root, rows, day, extra)
    issued = dt.datetime.now(dt.UTC).isoformat()
    packet = dict(issued=issued, day=day, through=through, schedule=hashlib.sha256(raw).hexdigest(),
                  sources=hashes, coverage=coverage, games={})
    for game in rows:
        gid = game["game_id"]
        if gid in values.index:
            packet["games"][str(gid)] = {**{k:game[k] for k in (*IDENTITY, "scheduled_time_utc")},
                                          "values":values.loc[gid].to_dict()}
    save(dest, packet)
    print(through, coverage, len(values))


if __name__ == "__main__":
    os.umask(0o077)
    run(Path.home()/".local/share/sportpredictor/v4", sys.argv[1], sys.stdin.buffer.read(), Path(sys.argv[2]))
