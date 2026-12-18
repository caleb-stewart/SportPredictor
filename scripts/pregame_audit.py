"""Audit recorded pregame forecasts on a verified local backup, without writing trial files."""

import datetime as dt
import gzip
import hashlib
import json
import math
from collections import Counter

from scripts.pregame_trial import SPEC
from scripts.season_trial import same_fixture
from services.pregame_models import close, predict, tier


def archive(folder, digest):
    if len(digest) != 64 or set(digest) - set("0123456789abcdef"):
        raise ValueError("Invalid digest")
    raw = gzip.decompress((folder / f"{digest}.json.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Changed snapshot")
    return json.loads(raw)


def check(pick, trial, spec, game):
    issued = dt.datetime.fromisoformat(trial["issued"])
    scheduled = dt.datetime.fromisoformat(trial["scheduled"])
    p = pick["home_probability"][pick["challenger"]]
    if not (
        all(
            pick[k] == trial[k]
            for k in (
                "league",
                "game_id",
                "game_date",
                "home_team_id",
                "away_team_id",
                "scheduled",
                "features_through",
                "model_sha256",
            )
        )
        and pick["game_date"] == game["game_date"]
        and same_fixture(pick, game)
        and trial["league"] == spec["league"]
        and trial["spec"] == SPEC[trial["league"]]
        and pick["snapshot"] == trial["schedule"]
        and pick["issued"] == trial["original_issued"]
        and pick["model_sha256"] == spec["v4"]
        and pick["training_through"] == spec["through"] <= pick["features_through"]
        and dt.date.fromisoformat(pick["features_through"]) + dt.timedelta(days=1)
        == dt.date.fromisoformat(pick["game_date"])
        and dt.datetime.fromisoformat(pick["issued"]) <= issued < scheduled
    ):
        raise ValueError("Mismatched trial provenance")
    expected = {"v4": p, **predict(p, pick["features"] | trial["extra"], spec["models"])}
    if (
        trial["detail"]["close"] != close(p)
        or set(expected) != set(trial["probabilities"])
        or any(
            not math.isclose(trial["probabilities"][k], v, abs_tol=1e-12, rel_tol=0)
            for k, v in expected.items()
        )
        or trial["detail"]["tiers"] != {k: tier(v) for k, v in expected.items()}
    ):
        raise ValueError("Forecast failed to reproduce")


def confirmed(lineup, pick, directory):
    observed = dt.datetime.fromisoformat(lineup["roster_observed"])
    issued = dt.datetime.fromisoformat(lineup["issued"])
    observation = json.loads((directory / observed.strftime("%Y%m%dT%H%M%S%fZ.json")).read_bytes())
    if not (
        dt.datetime.fromisoformat(pick["issued"]) <= issued < dt.datetime.fromisoformat(pick["scheduled"])
        and dt.timedelta() <= issued - observed <= dt.timedelta(minutes=10)
        and observation["observed"] == lineup["roster_observed"]
        and dt.datetime.fromisoformat(observation["scheduled"])
        == dt.datetime.fromisoformat(pick["scheduled"])
        and all(
            observation[k] == lineup[k] == pick[k]
            for k in ("home_team_id", "away_team_id", "game_id", "league")
        )
        and lineup["original_issued"] == pick["issued"]
        and lineup["model_sha256"] == pick["model_sha256"]
        and lineup["home_probability"]["original"] == pick["home_probability"][pick["challenger"]]
    ):
        raise ValueError("Unmatched roster evidence")
    for side in ("home", "away"):
        starters = [
            r["player"]
            for r in observation["roster"][side]
            if r["position"] == "G" and r["starter"] and not r["scratch"]
        ]
        if starters != [lineup["teams"][side]["starter"]] or not starters[0]:
            raise ValueError("Unmatched starter")
    return (dt.datetime.fromisoformat(pick["scheduled"]) - observed).total_seconds()


def snapshot(root):
    daily = root / "daily/20261214"
    latest = json.loads((daily / "latest.json").read_bytes())
    report = archive(daily / "reports", latest["digest"])
    if report != {k: v for k, v in latest.items() if k not in ("digest", "asof")}:
        raise ValueError("Latest report mismatch")
    rows = archive(daily / "schedules", report["schedule"])
    output = {"asof": latest["asof"], "report": latest["digest"]}
    for league, code in [("nhl", 4), ("whl", 1)]:
        raw = (daily / "pregame-study" / f"{league}-spec.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != SPEC[league]:
            raise ValueError("Unknown trial weights")
        spec = json.loads(raw)
        games = {r["game_id"]: r for r in rows if r["league_id"] == code}
        info = report["leagues"][league]
        study = info["pregame_trial"]
        counts = Counter()
        timing = []
        results = {k: Counter() for k in ["v4", *spec["models"]]}
        for path in sorted((daily / "pregame-trial").glob(f"{league}-*.json")):
            trial = json.loads(path.read_bytes())
            pick = json.loads((root / "shadow/20261214" / path.name).read_bytes())
            gid = trial["game_id"]
            game = games[gid]
            if path.stem != f"{league}-{gid}":
                raise ValueError("Unexpected trial filename")
            check(pick, trial, spec, game)
            for version in {trial["schedule"], trial["detail"]["current_schedule"]}:
                scheduled = [
                    g
                    for g in archive(daily / "schedules", version)
                    if g["league_id"] == code and g["game_id"] == gid
                ]
                if (
                    len(scheduled) != 1
                    or not same_fixture(pick, scheduled[0])
                    or scheduled[0]["game_date"] != pick["game_date"]
                    or any(scheduled[0][k] is not None for k in ("home_goal_count", "away_goal_count"))
                    or scheduled[0]["provider_final"]
                    or scheduled[0]["provider_pending_final"]
                ):
                    raise ValueError("Scored or mismatched pregame fixture")
            counts["issued"] += 1
            counts["close"] += int(trial["detail"]["close"])
            lineup_path = daily / "comparisons" / path.name
            lineup = None
            if lineup_path.exists():
                lineup = json.loads(lineup_path.read_bytes())
                timing.append(confirmed(lineup, pick, daily / "lineups" / path.stem))
                counts["lineups"] += 1
                counts["combined"] += int("combined" in lineup["home_probability"])
                counts["late"] += int((daily / "late-attempts" / path.name).exists())
            h, a = game["home_goal_count"], game["away_goal_count"]
            settled = (
                game["provider_final"]
                and not game["provider_pending_final"]
                and None not in (h, a)
                and h != a
            )
            for k, p in trial["probabilities"].items():
                results[k]["changed"] += int((p >= 0.5) != (trial["probabilities"]["v4"] >= 0.5))
                if settled:
                    results[k]["correct"] += int((p >= 0.5) == (h > a))
            if not settled:
                counts["pending"] += 1
                continue
            counts["settled"] += 1
            counts["close_settled"] += int(trial["detail"]["close"])
            box_path = daily / "players" / league / f"{gid}.json"
            if not box_path.exists():
                counts["missing_boxes"] += 1
                continue
            box = json.loads(box_path.read_bytes())
            if box["league"] != league or box["game_id"] != gid or box["game_date"] != pick["game_date"]:
                raise ValueError("Wrong final player file")
            if lineup:
                for side in ("home", "away"):
                    goalies = [g["id"] for g in box[side]["goalies"] if g["starter"]]
                    if box[side]["id"] != game[side + "_team_id"] or len(goalies) != 1:
                        raise ValueError("Ambiguous final goalie")
                    counts["matched" if goalies[0] == lineup["teams"][side]["starter"] else "switched"] += 1
        if any(counts[k] != study[k] for k in ["issued", "pending", "settled"]) or study["excluded"]:
            raise ValueError("Unreconciled trial totals")
        if counts["settled"]:
            for k, c in results.items():
                if c["correct"] != study["comparison"]["scores"][k]["correct"]:
                    raise ValueError("Unreconciled winner count")
        output[league] = {
            "counts": dict(counts),
            "results": results,
            "minutes": [round(min(timing) / 60, 1), round(max(timing) / 60, 1)] if timing else [],
        }
    return output


def rebuild_inputs(root):
    """Rebuild the stored player vectors using only boxes available at issuance."""
    import joblib
    import numpy as np
    import pandas as pd

    from scripts.offseason_replay import verify
    from scripts.player_trial import earlier_boxes
    from scripts.shadow_hockey_v4 import upcoming
    from scripts.v4_daily import prior_results
    from services.pregame_strength import projections

    daily = root / "daily/20261214"
    verify(root)
    counts = {}
    for league in ("nhl", "whl"):
        frozen = joblib.load(root / f"models/20261214/{league}/private.joblib")
        grouped = {}
        for path in sorted((daily / "pregame-trial").glob(f"{league}-*.json")):
            item = json.loads(path.read_bytes())
            detail = item["detail"]
            key = (item["game_date"], detail["current_schedule"], detail["box_digest"])
            grouped.setdefault(key, []).append(item)
        counts[league] = 0
        for (date, schedule, digest), records in grouped.items():
            now = min(dt.datetime.fromisoformat(r["issued"]) for r in records)
            day = dt.date.fromisoformat(date)
            rows = archive(daily / "schedules", schedule)
            history, missing = prior_results(rows, league, dt.date.fromisoformat(frozen["through"]), day)
            if missing:
                raise ValueError("Unresolved prior results at forecast time")
            past = (
                pd.concat([frozen["games"], history], ignore_index=True)
                if not history.empty
                else frozen["games"]
            )
            past = past[past.year >= 2025]
            boxes, sha = earlier_boxes(daily, league, set(past.game_id), now)
            if sha != digest or any(len(boxes) != item["detail"]["boxes"] for item in records):
                raise ValueError("Historical box set changed")
            ids = {item["game_id"] for item in records}
            targets = upcoming(
                [g for g in rows if g["game_id"] in ids and g["game_date"] == date],
                league,
                now,
                day - dt.timedelta(days=1),
            )
            if len(targets) != len(records):
                raise ValueError("Incomplete original slate")
            regenerated = projections(past, boxes, league, targets)
            for item in records:
                values = regenerated.loc[item["game_id"]].to_dict()
                if values.keys() != item["extra"].keys():
                    raise ValueError("Player feature names changed")
                for k, v in values.items():
                    np.testing.assert_allclose(v, item["extra"][k], rtol=0, atol=1e-13)
                counts[league] += 1
    return counts
