"""Capture first forecasts privately and compare them with final regular-season scores."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import joblib
import pandas as pd

from services.hockey_v4 import features
from services.trainer import compute_metrics

# Export only schedule identities and provider-confirmed results. Never accept
# a running score as an outcome, even if a clock is unavailable.
SQL = """
SELECT league_id,game_id,game_date,home_team_id,away_team_id,scheduled_time_utc,
 provider_final,provider_pending_final,home_goal_count,away_goal_count
FROM chl_games WHERE league_id IN (1,4) AND season_name LIKE '%Regular Season'
AND game_date>:after ORDER BY scheduled_time_utc,game_id
"""


def export_schedule(after):
    from sqlalchemy import text

    from db.session import SessionLocal

    with SessionLocal() as db:
        rows = db.execute(text(SQL), {"after": after}).mappings()
        return json.dumps([dict(r) for r in rows], default=str)


def upcoming(rows, league, asof, through):
    result = []
    for r in rows:
        if r["league_id"] != {"whl": 1, "nhl": 4}[league]:
            continue
        if (
            r["provider_final"]
            or r["provider_pending_final"]
            or not r["scheduled_time_utc"]
            or r["home_goal_count"] is not None
            or r["away_goal_count"] is not None
        ):
            continue
        start = dt.datetime.fromisoformat(r["scheduled_time_utc"])
        date = dt.date.fromisoformat(r["game_date"])
        if start <= asof or not 0 < (date - through).days <= 2:
            continue
        if not r["home_team_id"] or not r["away_team_id"] or r["home_team_id"] == r["away_team_id"]:
            continue
        result.append({**r, "game_date": pd.Timestamp(date), "year": date.year - int(date.month < 7)})
    return pd.DataFrame(result)


def first_write(path, data):
    # Hard-link an already synced file. Concurrent runs never replace the first pick.
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(json.dumps(data, sort_keys=True, allow_nan=False).encode())
        tmp.flush()
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            return False
    return True


def record(
    model_dir, rows, dest, *, history=None, quality=None, goalies=None, feature_date=None, snapshot=None
):
    path = model_dir / "private.joblib"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if f"{digest}  private.joblib" not in (model_dir / "sha256.txt").read_text().splitlines():
        raise ValueError("Model checksum mismatch")
    # Only load our own locally trained, trusted bundle.
    bundle = joblib.load(path)
    league = bundle["league"]
    frozen = dt.date.fromisoformat(bundle["through"])
    boundary = feature_date or frozen
    fixtures = upcoming(rows, league, dt.datetime.now(dt.UTC), boundary)
    if history is not None and not history.empty:
        if history.game_date.min().date() <= frozen or history.game_date.max().date() > boundary:
            raise ValueError("Additional results outside the pregame window")
        bundle["games"] = pd.concat([bundle["games"], history], ignore_index=True)
        bundle["quality"].update(quality or {})
        bundle["goalies"].update(goalies or {})
    if fixtures.empty:
        return 0
    inputs = features(bundle["games"], league, bundle["quality"], bundle["goalies"], fixtures).loc[
        fixtures.game_id
    ]
    probabilities = {
        name: model.predict_proba(inputs[bundle["columns"][name]])[:, 1]
        for name, model in bundle["models"].items()
    }
    dest.mkdir(parents=True, exist_ok=True)
    saved = 0
    for i, r in enumerate(fixtures.itertuples()):
        now = dt.datetime.now(dt.UTC)
        if dt.datetime.fromisoformat(r.scheduled_time_utc) <= now:
            continue
        pick = {
            "league": league,
            "game_id": r.game_id,
            "game_date": str(r.game_date.date()),
            "home_team_id": r.home_team_id,
            "away_team_id": r.away_team_id,
            "scheduled": r.scheduled_time_utc,
            "issued": now.isoformat(),
            "training_through": str(frozen),
            "features_through": str(boundary),
            "snapshot": snapshot,
            "features": inputs.iloc[i].to_dict(),
            "model_sha256": digest,
            "challenger": bundle["challenger"],
            "home_probability": {name: float(p[i]) for name, p in probabilities.items()},
            "source": "NHL and MoneyPuck.com" if league == "nhl" else "HockeyTech",
        }
        saved += first_write(dest / f"{league}-{r.game_id}.json", pick)
    return saved


def evaluate(rows, dest, league):
    lookup = {r["game_id"]: r for r in rows if r["league_id"] == {"whl": 1, "nhl": 4}[league]}
    pending = excluded = 0
    pairs = []
    for file in sorted(dest.glob(f"{league}-*.json")):
        pick = json.loads(file.read_text())
        r = lookup.get(pick["game_id"])
        if not r or not r["provider_final"] or r["provider_pending_final"]:
            pending += 1
            continue
        h, a = r["home_goal_count"], r["away_goal_count"]
        if (
            None in (h, a)
            or h == a
            or not r["scheduled_time_utc"]
            or any(pick[k] != r[k] for k in ["home_team_id", "away_team_id", "game_date"])
            or dt.datetime.fromisoformat(r["scheduled_time_utc"]) <= dt.datetime.fromisoformat(pick["issued"])
        ):
            excluded += 1
            continue
        probs = pick["home_probability"]
        pairs.append((int(h > a), probs["baseline"], probs[pick["challenger"]]))
    result = {"league": league, "pending": pending, "excluded": excluded, "settled": len(pairs)}
    if pairs:
        frame = pd.DataFrame(pairs, columns=["actual", "baseline", "challenger"])
        for k in ("baseline", "challenger"):
            metrics = compute_metrics(frame.actual.values, frame[k].values).as_dict()
            if not math.isfinite(metrics["auc"]):
                metrics["auc"] = None
            correct = frame[k].ge(0.5) == frame.actual
            selected = frame[k].ge(0.6) | frame[k].le(0.4)
            result[k] = {
                **metrics,
                "correct": int(correct.sum()),
                "selected": int(selected.sum()),
                "selected_correct": int(correct[selected].sum()),
            }
        result["additional_correct"] = result["challenger"]["correct"] - result["baseline"]["correct"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["export", "record", "evaluate"])
    parser.add_argument("--through", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--schedule", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == "export":
        print(export_schedule(args.through))
        return
    if not args.root or not args.schedule:
        parser.error("record and evaluate require --root and --schedule")
    rows = json.loads(args.schedule.read_text())
    run = args.through.strftime("%Y%m%d")
    dest = args.root / "shadow" / run
    for league in ("whl", "nhl"):
        if args.mode == "record":
            print(league, record(args.root / "models" / run / league, rows, dest))
        else:
            print(evaluate(rows, dest, league))


if __name__ == "__main__":
    main()
