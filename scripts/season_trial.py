"""Write pregame season-model forecasts and independently capture the active WHL forecast."""

import datetime as dt
import hashlib
import json
import math

import joblib
import pandas as pd

from scripts.compare_hockey_history import paired_interval
from scripts.shadow_hockey_v4 import first_write, upcoming
from scripts.train_hockey_v4 import scores
from services.hockey_season import season_features
from services.hockey_v4 import features

SPEC = {
    "nhl": "cd0e732f6da778d4afd6eb8179c2ae5b8eaf5be72cb9fd29b1d6e2f4114c4d52",
    "whl": "36fec6d6f63d8dbd3960e5d2f3036d7199fd24ef35ee64c2731955aedbc68c06",
}


def same_fixture(pick, row):
    return all(pick[k] == row[k] for k in ("game_id", "home_team_id", "away_team_id")) and (
        dt.datetime.fromisoformat(pick["scheduled"]) == dt.datetime.fromisoformat(row["scheduled_time_utc"])
    )


def capture_app(folder, app, fixtures, now):
    app_dir = folder / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    for row in app:
        g = fixtures.get(row["game_id"])
        if not g or not same_fixture(row, g) or not 0 <= row["probability"] <= 1:
            continue
        if dt.datetime.fromisoformat(row["predicted"]) <= now < dt.datetime.fromisoformat(row["scheduled"]):
            first_write(app_dir / f"whl-{row['game_id']}.json", {**row, "observed": now.isoformat()})


def forecast(folder, model_dir, league, fixtures, originals, history, spec):
    model_path = model_dir / "private.joblib"
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != spec["v4_sha256"]:
        raise ValueError("V4 bundle mismatch")
    bundle = joblib.load(model_path)
    cutoff = spec["through"]
    base = bundle["games"]
    for through in sorted({p.get("features_through", p["training_through"]) for p in originals.values()}):
        subset = {
            gid: p
            for gid, p in originals.items()
            if p.get("features_through", p["training_through"]) == through
        }
        targets = fixtures[fixtures.game_id.isin(subset)]
        if not cutoff <= through < targets.game_date.min().date().isoformat():
            raise ValueError("Invalid historical cutoff")
        games = base
        if not history.empty:
            more = history[history.game_date <= pd.Timestamp(through)]
            if not more.empty:
                games = pd.concat([base, more], ignore_index=True)
        season = season_features(games[games.year == targets.year.min()], targets)
        # The first batch of 13 V4 picks predates stored feature vectors.
        # Reconstruct only when the original model probability also reproduces.
        legacy = None
        for gid, pick in subset.items():
            inputs = pick.get("features")
            original = pick["home_probability"][pick["challenger"]]
            if inputs is None:
                if through != cutoff:
                    raise ValueError("Missing incremental inputs")
                if legacy is None:
                    legacy = features(base, league, bundle["quality"], bundle["goalies"], targets)
                inputs = legacy.loc[gid].to_dict()
            model = pick["challenger"]
            given = pd.DataFrame([inputs])[bundle["columns"][model]]
            if not math.isclose(
                original, float(bundle["models"][model].predict_proba(given)[0, 1]), abs_tol=1e-10
            ):
                raise ValueError("V4 replay mismatch")
            values = inputs | season.loc[gid].to_dict()
            data = {key: values[key] for key in spec["weights"]}
            logit = spec["intercept"] + sum(w * data[k] for k, w in spec["weights"].items())
            probability = 1 / (1 + math.exp(-logit))
            now = dt.datetime.now(dt.UTC)
            if (
                not dt.datetime.fromisoformat(pick["issued"])
                <= now
                < dt.datetime.fromisoformat(pick["scheduled"])
            ):
                continue
            trial = {
                k: pick[k]
                for k in (
                    "league",
                    "game_id",
                    "home_team_id",
                    "away_team_id",
                    "scheduled",
                    "game_date",
                    "source",
                )
            }
            trial.update(
                issued=now.isoformat(),
                features_through=through,
                original_issued=pick["issued"],
                features=data,
                spec_sha256=SPEC[league],
                v4_sha256=spec["v4_sha256"],
                v4=original,
                season=probability,
            )
            first_write(folder / "picks" / f"{league}-{gid}.json", trial)


def summarize(frame, reference, challengers):
    table = scores(frame, [reference, *challengers])
    for key in table:
        if not math.isfinite(table[key]["auc"]):
            table[key]["auc"] = None
    out = {"games": len(frame), "scores": table}
    winners = frame.copy()
    if reference == "app":
        # Rounded app probabilities occasionally obscure its actual winner.
        winners["app"] = frame.app_pick.astype(float)
        hits = frame.app_pick.eq(frame.home_win)
        table["app"].update(correct=int(hits.sum()), accuracy=float(hits.mean()))
    original = winners[reference].ge(0.5).eq(frame.home_win)
    for key in challengers:
        hit = winners[key].ge(0.5).eq(frame.home_win)
        table[key]["gained"] = int((hit & ~original).sum())
        table[key]["lost"] = int((original & ~hit).sum())
    if frame.game_date.dt.to_period("W").nunique() >= 8:
        out["weekly_intervals"] = {k: paired_interval(winners, reference, k) for k in challengers}
    return out


def evaluate(folder, rows, league, lineups):
    games = {r["game_id"]: r for r in rows if r["league_id"] == {"whl": 1, "nhl": 4}[league]}
    pairs = []
    status = {"issued": 0, "pending": 0, "excluded": 0, "settled": 0, "app_captured": 0}
    for path in sorted((folder / "picks").glob(f"{league}-*.json")):
        pick = json.loads(path.read_text())
        status["issued"] += 1
        g = games.get(pick["game_id"])
        start = dt.datetime.fromisoformat(pick["scheduled"])
        app_path = folder / "app" / path.name
        app = json.loads(app_path.read_text()) if app_path.exists() else None
        if app and (
            not g
            or not g["scheduled_time_utc"]
            or not same_fixture(app, g)
            or not dt.datetime.fromisoformat(app["predicted"])
            <= dt.datetime.fromisoformat(app["observed"])
            < start
        ):
            app = None
        status["app_captured"] += int(bool(app))
        if not g or not g["provider_final"] or g["provider_pending_final"]:
            status["pending"] += 1
            continue
        h, a = g["home_goal_count"], g["away_goal_count"]
        if (
            None in (h, a)
            or h == a
            or not g["scheduled_time_utc"]
            or not same_fixture(pick, g)
            or g["game_date"] != pick["game_date"]
            or pick["spec_sha256"] != SPEC[league]
            or not dt.datetime.fromisoformat(pick["original_issued"])
            <= dt.datetime.fromisoformat(pick["issued"])
            < start
        ):
            status["excluded"] += 1
            continue
        lineup = lineups.get(pick["game_id"])
        combined = None
        if (
            lineup
            and lineup["home_probability"]["original"] == pick["v4"]
            and lineup["home_win"] == int(h > a)
        ):
            combined = lineup["home_probability"]["combined"]
        pairs.append(
            {
                "game_date": pd.Timestamp(g["game_date"]),
                "home_win": int(h > a),
                "v4": pick["v4"],
                "season": pick["season"],
                "combined": combined,
                "app": app["probability"] if app else None,
                "app_pick": app["home_pick"] if app else None,
            }
        )
    if pairs:
        frame = pd.DataFrame(pairs)
        status["settled"] = len(frame)
        status["vs_v4"] = summarize(frame, "v4", ["season"])
        live = frame.dropna(subset=["app"]).copy()
        if len(live):
            live["app"] = live.app.astype(float)
            status["vs_app"] = summarize(live, "app", ["v4", "season"])
            common = live.dropna(subset=["combined"])
            if len(common):
                status["lineups_vs_app"] = summarize(common, "app", ["v4", "season", "combined"])
    return status


def run_trial(daily, dest, model_dir, league, day, rows, history, app, lineups):
    folder = daily / "season"
    spec_path = folder / "models" / f"{league}.json"
    if not spec_path.exists():
        return None
    raw = spec_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPEC[league]:
        raise ValueError("Unexpected season model")
    spec = json.loads(raw)
    (folder / "picks").mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.UTC)
    fixtures = upcoming(
        [r for r in rows if r["game_date"] == str(day)], league, now, day - dt.timedelta(days=1)
    )
    if not fixtures.empty:
        upcoming_games = {r["game_id"]: r for r in fixtures.to_dict("records")}
        if league == "whl":
            capture_app(folder, app, upcoming_games, now)
        originals = {}
        for gid, g in upcoming_games.items():
            path = dest / f"{league}-{gid}.json"
            if path.exists() and not (folder / "picks" / path.name).exists():
                p = json.loads(path.read_text())
                if (
                    same_fixture(p, g)
                    and p["game_date"] == str(day)
                    and p["league"] == league
                    and p["model_sha256"] == spec["v4_sha256"]
                ):
                    originals[gid] = p
        if originals:
            forecast(folder, model_dir, league, fixtures, originals, history, spec)
    return evaluate(folder, rows, league, lineups)
