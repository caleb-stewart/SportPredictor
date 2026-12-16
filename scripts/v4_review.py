"""Prospective, paired 100-game checkpoints. No production model controls."""

import datetime as dt
import json
import math

from scripts.shadow_hockey_v4 import first_write

TARGET = 100
VARIANTS = ("original", "goalie", "availability", "combined")


def model_digest(model_dir):
    manifest = model_dir / "sha256.txt"
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            if line.endswith("  private.joblib"):
                return line.split()[0]
    return None


def matches_original(trial, original, model_sha):
    if not model_sha or not original.exists() or trial.get("version") != "lineup-1":
        return False
    pick = json.loads(original.read_text())
    issued = dt.datetime.fromisoformat(trial["issued"])
    observed = dt.datetime.fromisoformat(trial["roster_observed"])
    return (
        model_sha == trial["model_sha256"]
        and all(
            pick[k] == trial[k]
            for k in (
                "game_id",
                "league",
                "game_date",
                "scheduled",
                "home_team_id",
                "away_team_id",
                "model_sha256",
            )
        )
        and pick["issued"] == trial["original_issued"]
        and dt.datetime.fromisoformat(pick["issued"]) <= issued < dt.datetime.fromisoformat(pick["scheduled"])
        and dt.timedelta() <= issued - observed <= dt.timedelta(minutes=10)
        and pick["home_probability"][pick["challenger"]] == trial["home_probability"]["original"]
        and all(0 <= trial["home_probability"].get(k, -1) <= 1 for k in VARIANTS)
    )


def paired_scores(games):
    scores = {}
    for variant in VARIANTS:
        correct = gained = lost = 0
        brier = log_loss = 0.0
        for game in games:
            values = game["home_probability"]
            y = game["home_win"]
            p = values[variant]
            hit = (p >= 0.5) == y
            original_hit = (values["original"] >= 0.5) == y
            correct += int(hit)
            gained += int(hit and not original_hit)
            lost += int(original_hit and not hit)
            brier += (p - y) ** 2
            log_loss -= math.log(max(1e-6, min(1 - 1e-6, p if y else 1 - p)))
        scores[variant] = {
            "correct": correct,
            "accuracy": correct / len(games),
            "brier": brier / len(games),
            "log_loss": log_loss / len(games),
            "gained": gained,
            "lost": lost,
        }
    return scores


def checkpoint(daily, league, eligible, *, asof, schedule, code, model_sha):
    """Freeze once at the first crossing, even if several games settle in one batch."""
    path = daily / "reviews" / f"{league}-{TARGET}.json"
    count = len(eligible)
    result = {
        "target": TARGET,
        "eligible": count,
        "remaining": max(0, TARGET - count),
        "status": "collecting",
    }
    if count >= TARGET and not path.exists():
        sample = sorted(
            eligible.values(), key=lambda g: (dt.datetime.fromisoformat(g["scheduled"]), g["game_id"])
        )[:TARGET]
        path.parent.mkdir(parents=True, exist_ok=True)
        first_write(
            path,
            {
                "league": league,
                "asof": asof,
                "schedule": schedule,
                "code": code,
                "model_sha256": model_sha,
                "version": "lineup-1",
                "target": TARGET,
                "games": sample,
                "scores": paired_scores(sample),
            },
        )
    if path.exists():
        frozen = json.loads(path.read_text())
        unchanged = (
            frozen["model_sha256"] == model_sha
            and frozen["league"] == league
            and len({g["game_id"] for g in frozen["games"]}) == TARGET
            and frozen["scores"] == paired_scores(frozen["games"])
            and all(eligible.get(g["game_id"]) == g for g in frozen["games"])
        )
        result.update(
            status="ready_for_review" if unchanged else "recheck_results",
            snapshot=str(path.relative_to(daily)),
            scores=frozen["scores"],
        )
    return result
