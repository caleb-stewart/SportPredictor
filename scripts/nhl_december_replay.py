"""Compare first receipts to aligned, retrospective NHL forecasts on December 19 and 20."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

from scripts import nhl_aligned_elo as aligned, nhl_combination_trial as nine
from scripts import nhl_evidence_audit as evidence, nhl_expanded_inputs as prepare
from scripts import nhl_expanded_trial as trial, nhl_forward_extension as prior
from scripts import nhl_penalty_trial as penalties, nhl_period_trial as period
from scripts.nhl_consensus import VERSION, save
from scripts.nhl_feed_delay import SLATE
from scripts.nhl_live_scorecard import receipt
from services.nhl_combination import estimate

OFFICIAL = "0f5fba84e75731f8c4aa0d745c85dfea73169f2f3ab7002bff1ff08fd0207b0e"
SCHEDULE = "4a058dc54ddc4cf2c9046af5549dd1339a6c0e9ccc112f3326fe865b2221f634"
PACKET = "ed9ea22a6c7e98f41223000a6ade841bdbe10d6ddce858aa51f63584916f71a9"
REBUILT = "8b8ba0bb944a330e5741e219d1f0925c9686620b83672ed061520f62fb87d79f"
DATES = ("2026-12-19", "2026-12-20")
DAILY = "daily/20261214"


def cohort(root):
    folder = root/"research/dec21"
    release = json.loads(gzip.decompress(prior.checked(folder/"official.json.gz", OFFICIAL).read_bytes()))
    if release["version"] != VERSION or release["league"] != "nhl":
        raise ValueError("Wrong website version")
    rows = json.loads(penalties.compact(prior.checked(folder/"penalty.json", SCHEDULE).read_bytes()))
    items = [r for r in rows if r["game_date"] in DATES]
    if (len({r["game_id"] for r in rows}) != len(rows)
            or any(sum(r["game_date"] == d for r in items) != 9 for d in DATES)):
        raise ValueError("Unexpected extension")
    for g in items:
        official = release["replays"][str(g["game_id"])]
        if (not period.confirmed(g) or g["league_id"] != 4 or official["date"] != g["game_date"]
                or official["trained"] >= official["date"] or g["counts"] is None
                or any(official[s] != g[s+"_team_id"] or official[s+"_goals"] != g[s+"_goal_count"]
                       for s in ("home", "away"))):
            raise ValueError("Unverified replay")
        g["replay"] = official["home_probability"]
    return rows, items


def reconstruct(args):
    root, game = args
    daily = root/DAILY
    spec = prior.read(root/"research/online-01/nhl-spec.json", aligned.SPEC)
    elo = prior.read(daily/"rating-lab/elo-frozen/nhl-spec.json", nine.ELO)
    base = receipt(daily, game)
    if base is None:
        raise ValueError("Missing original receipt")
    return aligned.replay(root, daily, base, spec, elo)


def extra_inputs(root):
    archive = root/"research/expanded"
    rows = prior.read(archive/"slates/2026-12-20.json", SLATE)
    packet = prior.read(archive/"packets/inputs-2026-12-20.json", PACKET)
    data, recent, fixtures = prepare.build_frame(root, rows, DATES[-1])
    rates, boxes = prepare.team_data(root, recent, fixtures, {})
    shifts, coverage = prepare.shifts(root, data, boxes, {})
    if any(v["through"] != prepare.LAST for v in coverage.values()):
        raise ValueError("Unexpected supplemental date")
    out = rates.join(logit(shifts)).loc[data.game_date.reindex(rates.index).isin(pd.to_datetime(list(DATES)))]
    for gid, item in packet["games"].items():
        np.testing.assert_allclose(out.loc[int(gid)].to_numpy(), [item["values"][k] for k in out.columns],
                                   atol=1e-10, rtol=0)
    return out


def build(root, dest):
    _, items = cohort(root)
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(reconstruct, (root, g)) for g in items]
        extra = extra_inputs(root)
        extra.to_csv(dest/"extras.csv")
        for t in tasks:
            result = t.result()
            save(dest/f"replay-{result['game_id']}.json", result)
    print("Reconstructed", len(items), "games")


def compare_saved(daily, gid, result):
    count = 0
    for folder, fields in [("nhl-combination-trial", {"full":"nine"}),
                           ("nhl-expanded-trial", {"reference":"reference", "half":"half"})]:
        path = daily/folder/f"pick-{gid}.json"
        if path.exists():
            stored = json.loads(path.read_bytes())
            if stored["baseline"] != result["likelihood"]:
                raise ValueError("Original probability changed")
            if stored["route"].startswith("fallback"):
                continue
            for field, key in fields.items():
                np.testing.assert_allclose(result[key], stored[field], atol=1e-10, rtol=0)
                count += 1
    return count


def verify_cache(cache):
    files = [cache/"extras.csv", *sorted(cache.glob("replay-*.json"))]
    manifest = "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in files)
    if hashlib.sha256(manifest.encode()).hexdigest() != REBUILT:
        raise ValueError("Aligned replay inputs changed")


def reconstruct_table(root, cache, *, include_inputs=False):
    verify_cache(cache)
    rows, items = cohort(root)
    daily = root/DAILY
    research = root/"research"
    spec = prior.read(research/"live-combination-01/combination.json", nine.DIGEST)
    mix = prior.read(research/"disagreement-01/metrics.json", trial.WEIGHTS)
    single = prior.read(research/"nhl-regulation-02/single.json", period.DIGEST)
    joint = prior.read(research/"penalty-ratings-01/spec.json", penalties.DIGEST)
    extra = pd.read_csv(cache/"extras.csv", index_col="game_id")
    if set(extra.index) != {g["game_id"] for g in items} or extra.index.has_duplicates:
        raise ValueError("Unmatched supplemental inputs")
    results = []
    comparisons = 0
    for day in DATES:
        history = [g for g in rows if g["game_date"] < day]
        period.advance(single, history, day)
        penalties.update(joint, history, day)
        for game in (g for g in items if g["game_date"] == day):
            gid = game["game_id"]
            aligned_elo = json.loads((cache/f"replay-{gid}.json").read_bytes())
            record = receipt(daily, game)
            if (aligned_elo["game_id"] != gid or aligned_elo["schedule"] != record["snapshot"]
                    or aligned_elo["reference"] != record["probabilities"]):
                raise ValueError("Wrong reconstructed game")
            p = record["probabilities"]["likelihood"]
            values = dict(record["probabilities"])
            values.update({k:aligned_elo["probabilities"][k] for k in nine.NAMES[5:7]})
            values["single"] = period.predict(single, game, p)
            values["joint"] = penalties.predict(joint, game, p)
            full, route = estimate(values, spec, game["home_team_id"], game["away_team_id"],
                                   nine.start(game), nine.history(spec, history, game))
            ref, half, _ = trial.predict(dict(inputs=values, full=full, route=route),
                                          extra.loc[gid].to_dict(), mix)
            result = dict(game_id=gid, game_date=pd.Timestamp(day), year=2026,
                          home_win=int(game["home_goal_count"] > game["away_goal_count"]),
                          likelihood=p, replay=game["replay"], nine=full, reference=ref, half=half)
            if include_inputs:
                result.update(values)
                result.update(extra.loc[gid].to_dict())
            comparisons += compare_saved(daily, gid, result)
            results.append(result)
    return pd.DataFrame(results).set_index("game_id", verify_integrity=True), comparisons


def grade(root, cache, dest):
    from scripts.train_hockey_v4 import scores
    new, matches = reconstruct_table(root, cache)
    old = evidence.forecast(evidence.load(root))
    parts = []
    for path, sha in [("live-combination-01/predictions.csv.gz", prior.NINE),
                      ("extension-result-01/release.csv.gz", prepare.power.EXTENSION)]:
        parts.append(pd.read_csv(prior.checked(root/"research"/path, sha),
                                 parse_dates=["game_date"], index_col="game_id"))
    earlier = pd.concat(parts, verify_integrity=True)
    pd.testing.assert_frame_equal(earlier[prior.KEYS], old[prior.KEYS], check_dtype=False, check_exact=False)
    old["nine"] = earlier.full
    methods = ["likelihood", "nine", "reference", "half"]
    cols = [*prior.KEYS, *methods[1:]]
    combined = pd.concat([old[cols], new[cols]], verify_integrity=True)
    if not combined.game_date.is_monotonic_increasing:
        raise ValueError("Overlapping dates")
    report = dict(complete_comparisons=matches,
                  max_shift=float((new.replay-new.likelihood).abs().max()))
    for key, group in [("extension",new), ("current",combined[combined.year == 2026]),
                       ("recent",combined[combined.year >= 2025])]:
        models = methods+["replay"] if key == "extension" else methods
        stats = scores(group, models)
        hit = group[models].ge(.5).eq(group.home_win, axis=0)
        for model in models:
            stats[model]["won"] = int((hit[model] & ~hit.likelihood).sum())
            stats[model]["lost"] = int((~hit[model] & hit.likelihood).sum())
        report[key] = stats
        print(key, len(group), {k:v["correct"] for k,v in stats.items()})
    dest.mkdir(exist_ok=False)
    new.to_csv(dest/"extension.csv")
    save(dest/"report.json", report)
    print("Matched", matches, "non-fallback probabilities")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    if not args.cache.exists():
        build(args.root, args.cache)
    grade(args.root, args.cache, args.dest)
