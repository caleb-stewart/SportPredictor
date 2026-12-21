"""Freeze the linear opportunity correction before the nine-member trial issues picks."""
import datetime as dt
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import logit

from scripts import nhl_home_opportunities as pp, nhl_opportunity_delay as stress
from scripts import nhl_expanded_inputs as prepare, nhl_expanded_verify as verify
from scripts.nhl_consensus import save, stamp
from scripts.nhl_opportunity_trial import RULE
from scripts.nhl_penalty_trial import compact
from scripts.nhl_period_trial import confirmed
from services.nhl_combination import NAMES
from scripts.nhl_refresh_trial import digest
from scripts.nhl_ice_time import correction
from scripts.nhl_forward_extension import checked, read


def coefficients(frame, boxes, calls):
    volume, advantage, projection, ready = pp.design(frame, boxes, calls)
    train = frame.year.lt(2026).to_numpy() & ready
    test = frame.year.eq(2026).to_numpy()
    if (train.sum() < 500 or not test.any() or not frame.year.is_monotonic_increasing
            or frame.game_date[train].max() >= frame.game_date[test].min()):
        raise ValueError("Invalid training window")
    # The favorite interaction is linear in log odds. Save its multiplier
    # separately so no estimate of a future nine-member pick is necessary.
    slope = np.zeros((len(frame), 9))
    slope[:, 6] = volume[:, 0]
    constant = np.column_stack([volume, advantage, np.zeros(len(frame)), projection])
    base = frame.twelve[train].to_numpy()
    x = constant[train] + slope[train]*logit(base)[:, None]
    delta = correction(x, np.vstack([constant[test], slope[test]]), base, frame.home_win[train].to_numpy())
    values = np.column_stack(np.split(delta, 2))
    values[~ready[test]] = 0
    return pd.DataFrame(values, index=frame.index[test], columns=["constant", "favorite"])


def verify_replay(root, coefs):
    research = root/"research"
    spec = read(research/RULE.weight_path, RULE.weights)
    expected = pd.read_csv(checked(research/"home-pp-01/predictions.csv.gz", stress.EXPECTED), index_col="game_id")
    current = expected[expected.year.eq(2026)]
    inputs = stress.reduced.history(root).loc[current.index]
    if len(inputs) != 584:
        raise ValueError("Incomplete comparison")
    for gid, row in inputs.iterrows():
        values = row[list(NAMES)].to_dict()
        votes = sum(p >= .5 for p in values.values())
        nine = dict(inputs=values, full=row.nine, route="unanimous" if votes in (0, 9) else "split")
        extra = coefs.loc[gid].to_dict()
        extra.update(row[prepare.RATINGS].to_dict())
        extra["discipline"] = logit(row.discipline)-logit(row.likelihood)
        p, adjusted, _ = RULE.predict(nine, extra, spec)
        np.testing.assert_allclose([p, adjusted], current.loc[gid, ["twelve","twelve_combined"]].to_numpy(float),
                                   atol=1e-10, rtol=0)
    print("Reproduced both forecasts for", len(inputs), "games")


def extend(root, rows, day, penalties, source):
    frame, boxes, calls = pp.load(root)
    upcoming = prepare.upcoming(rows, day)
    recent, missing = prepare.prior.prior_results(rows, "nhl", prepare.prior.FREEZE, dt.date.fromisoformat(day))
    if missing or recent.empty or recent.game_date.max().date().isoformat() != source["through"]:
        raise ValueError("Unexpected recent schedule")
    bridge = frame[frame.game_date.gt(str(prepare.prior.FREEZE))]
    details = recent.set_index("game_id", verify_integrity=True)
    cols = [*prepare.COLS, "home_win"]
    pd.testing.assert_frame_equal(bridge[cols].sort_index(), details[details.game_date.lt(RULE.first_date)][cols]
                                  .sort_index(), check_dtype=False)
    more = details[details.game_date.ge(RULE.first_date)]
    counts = {g["game_id"]:g for g in penalties}
    if len(counts) != len(penalties):
        raise ValueError("Duplicate penalty records")
    if set(more.index) != {g["game_id"] for g in penalties if RULE.first_date <= g["game_date"] < day}:
        raise ValueError("Missing completed fixtures")
    for gid, row in more.iterrows():
        g = counts[gid]
        if (not confirmed(g) or g["league_id"] != 4 or g["counts"] is None
                or str(row.game_date.date()) != g["game_date"] or
                any(g[k] != row[k] for k in ("home_team_id","away_team_id","home_goal_count","away_goal_count"))):
            raise ValueError("Penalty schedule mismatch")
        calls[gid] = g["counts"]
    # Refresh boxes from Dec 20 onwards. Earlier replays stay pinned.
    update = recent[recent.game_date.ge("2026-12-20")]
    files = sorted((root/"daily/20261214").glob("situations-????-??-??.csv.gz"), reverse=True)
    file = next(f for f in files if digest(f.read_bytes()) == source["sources"]["teams"])
    data = pd.read_csv(file, usecols=pp.power.COLUMNS)
    quality = pp.power.shot_quality(file, update)
    for side in ("home", "away"):
        selected = data[data.home_or_away.eq(side.upper()) & data.gameId.isin(quality)]
        if selected.team.replace(prepare.shots.ALIASES).ne(selected.gameId.map(details[side+"_code"])).any():
            raise ValueError("Wrong team")
    boxes.update(pp.power.power_boxes(data, pp.power.observations(data, update, quality)))
    frame = pd.concat([frame, more[cols], upcoming.set_index("game_id")[prepare.COLS]], verify_integrity=True)
    return coefficients(frame, boxes, calls)


def run(root, day, raw, dest):
    if day < RULE.first_date:
        raise ValueError("Wrong trial date")
    folder = root/"research/expanded"
    slate = (folder/"slates"/(day+".json")).read_bytes()
    prior = (folder/"packets"/dest.name).read_bytes()
    verify.check_packet(prior, prior, slate)
    source = json.loads(prior)
    if source["day"] != day or stamp(source["issued"]) > dt.datetime.now(dt.UTC):
        raise ValueError("Wrong expanded packet")
    # Archive aggregate penalty counts only for completed extension games.
    summary = json.dumps([g for g in json.loads(compact(raw)) if RULE.first_date <= g["game_date"] < day],
                         sort_keys=True, allow_nan=False).encode()
    coefs = extend(root, json.loads(slate), day, json.loads(summary), source)
    verify_replay(root, coefs)
    coverage = {k:source["coverage"][k] for k in ("events","teams")}
    coverage["penalties"] = dict(through=source["through"])
    inputs = dest.parent.parent/"counts"/(digest(summary)+".json")
    if not inputs.exists():
        save(inputs, json.loads(summary))
    checked(inputs, digest(summary))
    packet = dict(day=day, issued=dt.datetime.now(dt.UTC).isoformat(), through=source["through"],
                  coverage=coverage, schedule=digest(slate), expanded=digest(prior), counts=digest(summary), games={})
    for gid, item in source["games"].items():
        values = {k:item["values"][k] for k in (*prepare.RATINGS, "discipline")}
        values.update(coefs.loc[int(gid)].to_dict())
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("Invalid pregame inputs")
        packet["games"][gid] = dict(item, values=values)
    data = json.dumps(packet).encode()
    verify.check_packet(data, data, slate)
    save(dest, packet)
    print(day, len(packet["games"]), coverage)


if __name__ == "__main__":
    os.umask(0o077)
    run(Path.home()/".local/share/sportpredictor/v4", sys.argv[1], sys.stdin.buffer.read(), Path(sys.argv[2]))
