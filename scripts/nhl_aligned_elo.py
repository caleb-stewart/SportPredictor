"""Compute private Elo inputs from exactly the history used in the first website pick."""
import datetime as dt
import gzip
import json
import math
import os
from pathlib import Path
import re
import sys

from scripts import preview_hockey as preview
from scripts.elo_freeze import inputs
from scripts.nhl_combination_trial import ALIGNED_FROM, ELO
from scripts.nhl_consensus import END, IDENTITY, MODEL, SPEC, aligned, save, stamp, start
from scripts.nhl_live_scorecard import receipt
from scripts.nhl_refresh_trial import snapshot
from scripts.strength_trial import price


def replay(root, daily, base, spec, elo):
    issued = stamp(base["issued"])
    day = dt.date.fromisoformat(base["game_date"])
    digest = base["snapshot"]
    if (not re.fullmatch("[a-f0-9]{64}", digest) or base["spec"] != SPEC or base["model"] != MODEL
            or elo["v4"] != MODEL or elo["league"] != "nhl" or elo["through"] != str(preview.FREEZE)):
        raise ValueError("Inconsistent model or snapshot")
    raw = gzip.decompress((daily/"schedules"/(digest+".json.gz")).read_bytes())
    rows = json.loads(preview.checked(raw, digest))
    matches = [g for g in rows if g["league_id"] == 4 and g["game_id"] == base["game_id"]]
    if len(matches) != 1 or not aligned(base, matches[0]):
        raise ValueError("Original game mismatch")
    fixtures = preview.upcoming(matches, "nhl", issued, day-dt.timedelta(days=1))
    if len(fixtures) != 1:
        raise ValueError("Original game was not eligible")
    frame, games, history = preview.preview_inputs(root, daily, rows, "nhl", day, fixtures, asof=issued)
    forecasts, weights = preview.compare_nhl(frame, games, history, fixtures, spec)
    gid = base["game_id"]
    original = base["probabilities"]
    for current, frozen in [(forecasts.loc[gid].to_dict(), original), (weights, base["weights"])]:
        if current.keys() != frozen.keys() or not all(
                math.isclose(v, frozen[k], abs_tol=1e-10, rel_tol=0) for k,v in current.items()):
            raise ValueError("Original forecast did not reproduce")
    if str(games.game_date.max().date()) != base["features_through"]:
        raise ValueError("Original history cutoff changed")
    extra = inputs(games, fixtures).loc[gid].to_dict()
    probabilities = price(frame.loc[gid].to_dict() | extra, elo["models"])
    if not all(0 < v < 1 for v in probabilities.values()):
        raise ValueError("Invalid Elo components")
    return {**{k:base[k] for k in IDENTITY}, "scheduled":base["scheduled_time_utc"], "league":"nhl",
            "model_sha256":MODEL, "base_spec":SPEC, "base_issued":base["issued"], "schedule":digest,
            "features_through":base["features_through"], "reference":original, "spec":ELO,
            "probabilities":{"v4":original["v4"], **probabilities}}


def eligible(game, now):
    return (ALIGNED_FROM <= game["game_date"] < END and game["scheduled_time_utc"]
            and not game["provider_final"] and not game["provider_pending_final"]
            and game["home_goal_count"] is None and game["away_goal_count"] is None
            and 600 <= (start(game)-now).total_seconds() <= 36*3600)


def run(root, dest, source, probe=False):
    daily = root/"daily/20261214"
    spec = json.loads(preview.checked(source, SPEC))
    elo = json.loads(preview.checked((daily/"rating-lab/elo-frozen/nhl-spec.json").read_bytes(), ELO))
    now = dt.datetime.now(dt.UTC)
    rows, _ = snapshot(daily, now)
    done, failed = [], {}
    for game in rows:
        gid = game["game_id"]
        path = dest/f"nhl-{gid}.json"
        if not eligible(game, now) or (not probe and path.exists()):
            continue
        base = receipt(daily, game)
        if not base or stamp(base["issued"]) > now:
            continue
        try:
            item = replay(root, daily, base, spec, elo)
            issued = dt.datetime.now(dt.UTC)
            if not eligible(game, issued):
                continue
            if not probe:
                save(path, dict(item, issued=issued.isoformat()))
            done.append(gid)
        except (ValueError, KeyError, OSError, TypeError, ArithmeticError) as exc:
            failed[gid] = str(exc)
    print("Matched original forecasts", done, "errors", failed)
    if failed:
        raise RuntimeError("Incomplete snapshot replay")


if __name__ == "__main__":
    os.umask(0o077)
    run(Path("/data"), Path("/evidence"), Path("nhl-spec.json").read_bytes(), "--probe" in sys.argv)
