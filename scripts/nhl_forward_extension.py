"""Reconstruct all frozen NHL comparisons on the next four completed dates."""
import argparse
import datetime as dt
import gzip
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from scripts import goal_replay, train_hockey_v4
from scripts import elo_freeze, nhl_combination_trial as trial, nhl_penalty_trial as penalties
from scripts import nhl_period_trial as period, nhl_possession, nhl_shot_context as shots
from scripts import nhl_situations, nhl_starter_projection as starter, rating_lab
from scripts.export_final_replays import EXPERIMENT, FREEZE, TRUSTED, checked as verify_bytes
from scripts.nhl_consensus_replay import HASHES, checked
from scripts.nhl_disagreement import MODELS, load
from scripts.nhl_ice_time import evaluate
from scripts.preview_hockey import SPEC, nhl_components
from scripts.release_nhl import MEMBERS, update_probabilities
from scripts.v4_daily import prior_results
from services.hockey_season import season_features
from services.hockey_v4 import features
from services.nhl_combination import NAMES, estimate, pooled

OFFICIAL = "5ba3199a9bed91b30a59e7a056c27d9b6015aa5b4b1892007f15148a725cfcd3"
SCHEDULE = "c127c7e582b029b4e85dec87a7348a337beee750775bbec3a0aec51ec2a40b2d"
UNITS = "3353b637227b3b8202832a2536ff95d6ca1172f939c4e7f762389f0ccd789cf0"
TEAMS = "39b1c2f6c250f2c30020932d690cfc8cb19a371e7338092aa0d06b3ac15736b3"
ORIGINAL = "0e52ba45cf538412d71688acfd84e11b5a8d24f6b694a5016150aee09a17ed53"
QUALITY = "522a98bb2cfa70e61dbeab71b20eac700460cc3e0c3d85e0a20d71edfe5ea809"
WEIGHTS = "9d3468e5bf5a63bd78d2733d29c1d8600bd856a40d99919beae4edbb59c4dccc"
NINE = "dbff2533a50cf60f73965fbfeefab6edf4e08f8c5712845471b102b997621e28"
FOURTEEN = "e79516b06cfd5b5747c3a6d9edad58c60618abe3e97a47601bd59b3e092cd935"
DATES = {"2026-12-15": 11, "2026-12-16": 4, "2026-12-17": 8, "2026-12-18": 8}
KEYS = ["year", "game_date", "home_win", "likelihood"]
METHODS = ["likelihood", "pooled", "full", "pooled_full"]


def read(file, digest):
    return json.loads(checked(file, digest).read_bytes())


def cohort(root):
    research = root / "research"
    old = load(root)
    official = json.loads(gzip.decompress(checked(
        research / "extension-01/official.json.gz", OFFICIAL).read_bytes()))["replays"]
    archive = pd.read_parquet(checked(research / "pregame-prices/games.parquet", HASHES["games"]))
    archive = archive.set_index("game_id", verify_integrity=True)
    archive["game_date"] = pd.to_datetime(archive.game_date)
    new = archive[(archive.index // 10000 % 100 == 2) & archive.game_date.isin(pd.to_datetime(list(DATES)))]
    new = new.sort_index().sort_values("game_date", kind="stable").copy()
    if (new.game_date.dt.strftime("%Y-%m-%d").value_counts().to_dict() != DATES
            or old.game_date.max().date() != FREEZE):
        raise ValueError("Incomplete extension")
    for gid, g in new.iterrows():
        source = official[str(gid)]
        if (source["date"] != str(g.game_date.date()) or source["trained"] >= source["date"]
                or source["home"] != g.home_team_id or source["away"] != g.away_team_id
                or source["home_goals"] != g.home_score or source["away_goals"] != g.away_score
                or g.home_score == g.away_score):
            raise ValueError(f"Official replay conflict at {gid}")
    new["likelihood"] = [official[str(i)]["home_probability"] for i in new.index]
    new["year"] = new.index // 1000000
    new["home_win"] = (new.home_score > new.away_score).astype(old.home_win.dtype)
    data = pd.concat([old, new[KEYS]], verify_integrity=True)
    aligned = archive.loc[data.index]
    pd.testing.assert_series_equal(aligned.game_date, data.game_date)
    return data.join(aligned.drop(columns=["game_date", "season"])), new.index


def check_prior(frame, values, keys):
    keys = list(keys)
    prior = values.index.intersection(frame.index[frame.game_date <= str(FREEZE)])
    if len(prior) < 535 or not values.index.is_unique:
        raise ValueError("Incomplete parity check")
    np.testing.assert_allclose(values.loc[prior, keys], frame.loc[prior, keys], atol=1e-10, rtol=0)


def corrections(root, frame, name):
    if name == "weighted":
        players, _ = shots.boxes(root, frame, starter.contributions, starter.PLAYERS)
        _, projected, ready, *_ = starter.goalie_forecasts(frame, players)
        matrix = projected[:, :1]
    else:
        if name == "discipline":
            boxes, _ = nhl_possession.boxes(root, frame)
        else:
            boxes, _ = shots.boxes(root, frame)
        inputs, ready = shots.histories(frame, boxes, (name,))
        matrix = inputs[name]
    out = evaluate(frame[KEYS].copy(), {name: matrix}, ready)
    check_prior(frame, out, [name])
    return out[[name]]


def ratings(root, frame, idx):
    research = root / "research"
    daily = root / "daily" / EXPERIMENT
    rows = json.loads(verify_bytes(gzip.decompress(
        (daily / "schedules" / f"{SCHEDULE}.json.gz").read_bytes()), SCHEDULE))
    recent, missing = prior_results(rows, "nhl", FREEZE, dt.date(2026, 12, 19))
    if missing or set(recent.game_id) != set(idx):
        raise ValueError("Incomplete Home Lab results")
    bundle = joblib.load(checked(root / "models" / EXPERIMENT / "nhl/private.joblib", TRUSTED["nhl"]))
    games = pd.concat([bundle["games"], recent], ignore_index=True)
    quality = read(daily / "quality-2026-12-19.json", QUALITY)["quality"]
    quality = {int(k): np.asarray(v) for k, v in quality.items()}
    if quality.keys() != set(idx):
        raise ValueError("Missing shot quality")
    # No new goalie boxes were present in the frozen Home Lab release.
    inputs = features(games, "nhl", {**bundle["quality"], **quality}, bundle["goalies"])
    spec = read(research / "online-01/nhl-spec.json", SPEC)
    season = games.loc[games.year == 2026, "game_id"]
    test = inputs.loc[season].copy()
    test["v4"] = bundle["models"]["blend"].predict_proba(test[bundle["columns"]["blend"]])[:, 1]
    out = nhl_components(test, games, None, spec)[MEMBERS].copy()
    recent_keys = recent.set_index("game_id")[["game_date", "home_win"]]
    pd.testing.assert_frame_equal(recent_keys.loc[idx], frame.loc[idx, recent_keys.columns], check_dtype=False)
    p = update_probabilities(recent_keys.join(out), spec["initial"])
    np.testing.assert_allclose(p.loc[idx], frame.loc[idx, "likelihood"], rtol=0, atol=1e-10)
    elo = read(research / "elo-frozen/nhl-spec.json", trial.ELO)
    if spec["through"] != str(FREEZE) or elo["through"] != str(FREEZE):
        raise ValueError("Inconsistent Home Lab boundary")
    columns = [*rating_lab.KEYS, "home_goal_count", "away_goal_count"]
    full = games.set_index("game_id")[columns].join(inputs).join(elo_freeze.inputs(games))
    full = full.join(season_features(games)).join(goal_replay.matchups(games))
    for key in goal_replay.RATES:
        full["delta_" + key] = full["home_" + key] - full["away_" + key]
    train, test = full[full.year < 2026], full.loc[season]
    # Independently reproduce the season-opening fits. Home Lab refreshed
    # these six models on December 14, so keep the two vintages separate.
    original = pd.DataFrame(index=test.index)
    groups = rating_lab.variants("nhl")
    for key in ("season", "linked"):
        original[key] = rating_lab.fit_predict(key, train, test, groups[key])
    original["v4"] = train_hockey_v4.replay(full, {"blend": groups["single"]}, [2026]).blend
    original["poisson"] = goal_replay.predict(full, groups["single"], 2026).poisson
    for key in ("k10_r50__svm", "linked__svm"):
        fit = elo_freeze.coefficients(train, elo_freeze.candidates()[key], True)
        original[key] = elo_freeze.score(test, fit)
        out[key] = elo_freeze.score(test, elo["models"][key])
    original["likelihood"] = update_probabilities(recent_keys.join(original), spec["initial"])
    observed = {}
    for file, digest, subset, q in (
        (root / "snapshots/2026-12-14/moneypuck.csv.gz", ORIGINAL, bundle["games"], bundle["quality"]),
        (research / "extension-01/teams.csv.gz", TEAMS, recent, quality),
    ):
        data = pd.read_csv(checked(file, digest), usecols=nhl_situations.COLUMNS)
        observed.update(nhl_situations.observations(data, subset, q))
    full = full.join(nhl_situations.context(games, observed))
    plans = {"slow_credit": nhl_situations.plans()["slow_credit"],
             "replace_slow_win": rating_lab.variants("nhl")["replace_slow_win"]}
    for key, columns in plans.items():
        out[key] = rating_lab.fit_predict(key, full[full.year < 2026], full.loc[season], columns)
        original[key] = out[key]
    check_prior(frame, original, original.columns.drop("likelihood"))
    out["likelihood"] = p
    return {"release": out.loc[idx], "season": original.loc[idx]}


def consensus(values, weights, adjusted):
    p = np.array([values[k] for k in MODELS])
    if not ((p > 0) & (p < 1)).all():
        raise ValueError("Invalid component")
    if (p >= .5).all() or (p < .5).all():
        return adjusted
    return float(expit(logit(p) @ weights))


def extend(research, frame, idx, estimates, offsets):
    single = read(research / "nhl-regulation-02/single.json", period.DIGEST)
    joint = read(research / "penalty-ratings-01/spec.json", penalties.DIGEST)
    spec = read(research / "live-combination-01/combination.json", trial.DIGEST)
    mix = read(research / "disagreement-01/metrics.json", WEIGHTS)
    if (mix["columns"] != MODELS or spec["names"] != list(NAMES)
            or any(s["through"] != str(FREEZE) for s in (single, joint, spec))):
        raise ValueError("Wrong forecast specification")
    weights = mix["weights"]["pooled"]["2026"]
    rows = json.loads(penalties.compact(checked(research / "units/schedule.json", UNITS).read_bytes()))
    rows = [r for r in rows if r["game_date"] in DATES]
    if len(rows) != len(idx) or {r["game_id"] for r in rows} != set(idx):
        raise ValueError("Unmatched official schedule")
    table = frame.loc[idx, KEYS[:3]].join(estimates, validate="one_to_one")
    for key in offsets:
        table[key] = expit(logit(table.likelihood) + offsets[key])
    for row in rows:
        gid = row["game_id"]
        g = frame.loc[gid]
        if (not period.confirmed(row) or row["counts"] is None
                or row["game_date"] != str(g.game_date.date()) or row["ending"] != g.period_ending
                or trial.start(row) != pd.Timestamp(g.time_start)
                or any(row[s+"_team_id"] != g[s+"_team_id"] or row[s+"_goal_count"] != g[s+"_score"]
                       for s in ("home", "away"))):
            raise ValueError(f"Schedule mismatch at {gid}")
    for day in sorted(DATES):
        prior = [r for r in rows if r["game_date"] < day]
        period.advance(single, prior, day)
        penalties.update(joint, prior, day)
        for row in (r for r in rows if r["game_date"] == day):
            gid = row["game_id"]
            base = table.at[gid, "likelihood"]
            table.at[gid, "single"] = period.predict(single, row, base)
            table.at[gid, "joint"] = penalties.predict(joint, row, base)
            values = table.loc[gid, MODELS].to_dict()
            adjusted, route = estimate(values, spec, row["home_team_id"], row["away_team_id"],
                                       trial.start(row), trial.history(spec, prior, row))
            if route == "no_history":
                raise ValueError("Missing schedule history")
            table.at[gid, "pooled"] = pooled(values, spec)
            table.at[gid, "full"] = adjusted
            table.at[gid, "pooled_full"] = consensus(values, weights, adjusted)
    return table


def grade(data):
    p = data[METHODS]
    if (not ((p > 0) & (p < 1)).all().all() or data.index.has_duplicates or not len(data)
            or not data.home_win.isin([0, 1]).all()):
        raise ValueError("Incomplete predictions")
    hit = p.ge(.5).eq(data.home_win, axis=0)
    return {name: dict(games=len(data), correct=int(hit[name].sum()), accuracy=float(hit[name].mean()),
                       brier=float(((p[name]-data.home_win)**2).mean()),
                       gained=int((hit[name] & ~hit.likelihood).sum()),
                       lost=int((~hit[name] & hit.likelihood).sum()),
                       shortfall=max(0, (62*len(data)+99)//100-int(hit[name].sum())))
            for name in METHODS}


def compare(research, new):
    nine = pd.read_csv(checked(research / "live-combination-01/predictions.csv.gz", NINE),
                       parse_dates=["game_date"], index_col="game_id")
    fourteen = pd.read_csv(checked(research / "split-01/predictions.csv.gz", FOURTEEN),
                           parse_dates=["game_date"], index_col="game_id")
    pd.testing.assert_frame_equal(nine[KEYS], fourteen[KEYS])
    old = nine[KEYS+["pooled", "full"]].join(fourteen[["pooled_full"]], validate="one_to_one")
    history = pd.concat([old, new[old.columns]], verify_integrity=True)
    return {"extension": grade(new), "current": grade(history[history.year == 2026]),
            "recent": grade(history[history.year >= 2025])}


def run(root, dest):
    research = root / "research"
    frame, idx = cohort(root)
    fits = ratings(root, frame, idx)
    # All three models are additive offsets, fitted solely on earlier seasons.
    offsets = {}
    for key in ("discipline", "style", "weighted"):
        predictions = corrections(root, frame, key)
        offsets[key] = logit(predictions.loc[idx, key]) - logit(frame.loc[idx, "likelihood"])
    dest.mkdir(parents=True, exist_ok=False)
    metrics = {}
    for name, values in fits.items():
        new = extend(research, frame, idx, values, offsets)
        metrics[name] = compare(research, new)
        new.to_csv(dest / f"{name}.csv.gz", compression={"method": "gzip", "mtime": 0})
        for group, results in metrics[name].items():
            print(name, group, {k: v["correct"] for k, v in results.items()})
    (dest / "metrics.json").write_text(json.dumps(metrics, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
