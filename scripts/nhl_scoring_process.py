"""Replay pregame NHL forecasts from regulation scoring intensities."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

from scripts import nhl_home_opportunities as pp, nhl_possession
from scripts.nhl_forward_extension import KEYS, checked, read
from scripts.nhl_home_calibration import SLATE, TEAMS, audit
from scripts.nhl_ice_time import evaluate
from scripts.nhl_opportunity_delay import EXPECTED
from scripts.nhl_travel_distance import BASES

LITE = "5695ff89dde27cfb8579c782b32a52e0d20a41e33238193439bb8184868c303d"
NAMES = ["constant", "state", "split", "early", "shots", "blend"]
CLOCK = ["game_id", "game_date", "period", "time_in_period", "owner_team", "event_type"]
FIELDS = ["game_date", "home_team", "away_team", "home_score", "away_score", "period_ending"]
CENTRE = 12
BUCKET = np.clip(np.arange(-CENTRE, CENTRE+1), -2, 2) + 2
PHASE = np.sign(np.arange(5)-2) + 1


def schedule(root):
    folder = root/"research"
    frame = pd.read_csv(checked(folder/"home-pp-01/predictions.csv.gz", EXPECTED),
                        index_col="game_id", parse_dates=["game_date"])
    prior = pp.power.sources(root)[FIELDS]
    slate = read(folder/"expanded/slates/2026-12-21.json", SLATE)
    recent = pd.DataFrame([g for g in slate if "2026-12-19" <= g["game_date"] <= "2026-12-20"])
    if not (recent.provider_final & ~recent.provider_pending_final & recent.verified_stats).all():
        raise ValueError("Unverified extension")
    recent["game_date"] = pd.to_datetime(recent.game_date)
    recent = recent.rename(columns={"ending":"period_ending", **{
        s+field:s+dest for s in ("home", "away")
        for field, dest in [("_code", "_team"), ("_goal_count", "_score")]}})
    games = pd.concat([prior, recent.set_index("game_id")[FIELDS]], verify_integrity=True)
    pd.testing.assert_series_equal(games.game_date, frame.game_date)
    if not (games.home_score > games.away_score).eq(frame.home_win).all():
        raise ValueError("Changed final score")
    return frame, games, recent.game_id


def load(root, alternate=False):
    frame, games, extra = schedule(root)
    prior = games.drop(index=extra)
    folder = root/"research"
    archived = pd.read_parquet(checked(folder/"pregame-prices/playbyplay.parquet", nhl_possession.DIGEST),
                               columns=CLOCK+["event_id"],
                               filters=[("event_type", "in", ["goal", "shot-on-goal"]), ("period", "<=", 3)])
    archived = archived[archived.game_id.isin(prior.index)]
    latest = pd.read_parquet(checked(folder/"expanded/sportsdataverse/play_by_play_lite_2027.parquet", LITE),
                             columns=["game_id", "game_date", "period", "period_time", "event_team_abbr",
                                      "event_type", "event_id"],
                             filters=[("event_type", "in", ["GOAL", "SHOT"]), ("period", "<=", 3)])
    latest = latest.rename(columns={"period_time":"time_in_period", "event_team_abbr":"owner_team"})
    latest["time_in_period"] += ":00"
    latest["event_type"] = latest.event_type.map({"GOAL":"goal", "SHOT":"shot-on-goal"})
    overlap = prior.index[prior.index // 1000000 == 2026]
    def common(x):
        return x.loc[x.game_id.isin(overlap), CLOCK].sort_values(CLOCK, ignore_index=True)
    a, b = common(archived), common(latest)
    for x in (a, b):
        if set(x.game_id) != set(overlap):
            raise ValueError("Missing overlap game")
    goals = [x[x.event_type.eq("goal")].reset_index(drop=True) for x in (a, b)]
    clocks = [pd.to_timedelta(x.pop("time_in_period")).dt.total_seconds()/60 for x in goals]
    pd.testing.assert_frame_equal(*goals, check_dtype=False)
    if (clocks[0]-clocks[1]).abs().max() > 1:
        raise ValueError("Goal clock discrepancy")
    diff = a.value_counts().subtract(b.value_counts(), fill_value=0).abs()
    print("Overlap event differences", diff.groupby(level="event_type").sum().to_dict())
    if alternate:
        archived = archived[~archived.game_id.isin(overlap)]
    events = pd.concat([archived, latest if alternate else latest[latest.game_id.isin(extra)]],
                       ignore_index=True)
    exposure, totals, valid = summarize(games, events)
    print("Overlap games", len(overlap), "accepted", valid.sum(), "rejected", games.index[~valid].tolist()[:10])
    return frame, exposure, totals, valid


def summarize(games, events):
    """Return hours, [goal, shot] counts by side and an update mask in schedule order."""
    x = events.copy()
    if (not x.period.isin([1, 2, 3]).all() or not x.game_id.isin(games.index).all()
            or not x.event_type.isin(["goal", "shot-on-goal"]).all()
            or not x.time_in_period.str.fullmatch(r"[01]\d:[0-5]\d:00|20:00:00", na=False).all()):
        raise ValueError("Invalid regulation sequence")
    x["time"] = ((x.period.astype(int)-1)*1200 + x.time_in_period.str[:2].astype(int)*60
                 + x.time_in_period.str[3:5].astype(int))
    x = x.sort_values(["game_id", "time", "event_id"], ignore_index=True)
    gid = x.game_id
    home = x.owner_team.eq(gid.map(games.home_team))
    goal = x.event_type.eq("goal")
    bad = (~home & x.owner_team.ne(gid.map(games.away_team))
           | x.game_date.ne(gid.map(games.game_date.dt.strftime("%Y-%m-%d")))
           | x.duplicated(["game_id", "event_id"], keep=False)
           | (goal & x.time.eq(0)))
    valid = games.index.isin(gid) & ~games.index.isin(gid[bad])
    overtime = games.period_ending.isin(["OT", "SO"])
    diff = games.home_score-games.away_score
    if (not games.period_ending.isin(["REG", "OT", "SO"]).all() or diff.eq(0).any()
            or not diff[overtime].abs().eq(1).all()):
        raise ValueError("Invalid end of game")
    for own, other in [("home", "away"), ("away", "home")]:
        team = games[own+"_score"]
        target = team - (overtime & team.gt(games[other+"_score"])).astype(int)
        observed = gid[goal & home.eq(own == "home")].value_counts().reindex(games.index, fill_value=0)
        valid &= target.eq(observed).to_numpy()

    score = np.where(home, 1, -1)*goal.astype(int)
    margin = score.groupby(gid).cumsum()-score
    bucket = np.clip(margin.to_numpy(), -2, 2)+2
    current = x.time.to_numpy()
    previous = x.time.groupby(gid).shift(fill_value=0).to_numpy()
    idx = games.index.get_indexer(gid)
    exposure = np.zeros((len(games), 2, 5))
    totals = np.zeros((len(games), 2, 5, 2, 2))
    # Each interval belongs to the margin immediately before the next event.
    last = ~gid.duplicated(keep="last").to_numpy()
    final = np.clip((margin+score).to_numpy()[last], -2, 2)+2
    for band, (a, b) in enumerate([(0, 3300), (3300, 3600)]):
        elapsed = np.clip(current, a, b)-np.clip(previous, a, b)
        np.add.at(exposure[:, band], (idx, bucket), elapsed)
        np.add.at(exposure[:, band], (idx[last], final), b-np.clip(current[last], a, b))
    key = (idx, (current > 3300).astype(int), bucket, (~home).astype(int).to_numpy())
    np.add.at(totals[..., 0], key, goal.to_numpy())
    np.add.at(totals[..., 1], key, .1)
    if not np.all(exposure[valid].sum(axis=2) == [3300, 300]):
        raise ValueError("Unaccounted ice time")
    return exposure/3600, totals, valid


def estimate(frame, hours, counts, valid):
    """Return all pregame hazards before simulating the games in one batch."""
    if (frame.index.has_duplicates or not frame.game_date.is_monotonic_increasing
            or not frame.year.is_monotonic_increasing or frame[TEAMS].isna().any().any()):
        raise ValueError("Expected ordered games")
    teams = pd.Index(pd.unique(pd.concat([frame[k] for k in TEAMS])))
    ids = np.column_stack([teams.get_indexer(frame[k]) for k in TEAMS])
    # Team, attack/defense, behind/even/ahead, observed/expected, goals/early goals/shots.
    record = np.zeros((len(teams), 2, 3, 2, 3))
    seen = np.zeros(len(teams), int)
    ready = np.zeros(len(frame), bool)
    time = np.full((2, 5, 1, 1), 8.)
    league = time*np.array([[3.1, 3.1], [2.8, 2.8]])
    rates = np.empty((len(frame), len(NAMES), 2, 5, 2))
    year = None
    for ix in frame.groupby("game_date", sort=False).indices.values():
        season = frame.year.iloc[ix[0]]
        if year != season:
            record *= .5
            year = season
        if np.unique(ids[ix]).size != 2*len(ix):
            raise ValueError("Repeated club date")
        ready[ix] = (seen[ids[ix]] >= 5).all(axis=1)
        base = league/time
        flat = league[..., 0].sum(axis=(0, 1))/time.sum()
        for side in (0, 1):
            attack, defense = ids[ix, side], ids[ix, 1-side]
            profile = record[attack, 0]
            opponent = record[defense, 1, ::-1]
            if side:
                profile, opponent = profile[:, ::-1], opponent[:, ::-1]
            multiplier, split = 1., 1.
            for club in (profile, opponent):
                total = club.sum(axis=1)
                overall = (45+total[:, 0])/(45+total[:, 1])
                multiplier *= overall
                partial = (25*overall[:, :1]+club[:, :, 0, 0])/(25+club[:, :, 1, 0])
                split *= partial[:, PHASE]
            goals, early, shots = multiplier.T
            rates[ix, 0, :, :, side] = flat[side]*goals[:, None, None]
            factors = np.stack([np.broadcast_to(x, split.shape) for x in
                                (goals[:, None], split, early[:, None], shots[:, None],
                                 np.sqrt(shots*goals)[:, None])], axis=1)
            rates[ix, 1:, :, :, side] = base[:, :, side, 0]*factors[:, :, None, :]

        use = ix[valid[ix]]
        expected = hours[use, :, :, None, None]*base
        pair = np.stack([counts[use], expected], axis=-2)
        # Per game, margin, scoring side, observed/expected, statistic.
        updates = np.stack([pair[..., 0].sum(axis=1), pair[:, 0, ..., 0],
                            pair[..., 1].sum(axis=1)], axis=-1)
        grouped = np.stack([updates[:, PHASE == i].sum(axis=1) for i in range(3)], axis=1)
        for side in (0, 1):
            clubs = ids[use, side]
            seen[clubs] += 1
            record[clubs] *= .5**(1/35)
            # Away sees the reverse margin, and away goals are its attack events.
            own = grouped if side == 0 else grouped[:, ::-1, ::-1]
            record[clubs] += own.swapaxes(1, 2)
        time += hours[use].sum(axis=0)[..., None, None]
        league += counts[use].sum(axis=0)
    return rates, ready


def simulate(rates):
    """Uniformize two continuous-time chains. Reflect jumps beyond the margin grid."""
    if rates.shape[1:] != (2, 5, 2) or not np.isfinite(rates).all() or rates.min() < 0:
        raise ValueError("Invalid scoring hazards")
    mass = np.zeros((len(rates), len(BUCKET)))
    mass[:, CENTRE] = 1.
    for band, duration in enumerate([55/60, 5/60]):
        step = rates[:, band][:, BUCKET].copy()
        step[:, -1, 0] = step[:, 0, 1] = 0.
        speed = np.maximum(step.sum(axis=2).max(axis=1, keepdims=True), 1.)
        home, away = (step/speed[:, :, None]).transpose(2, 0, 1)
        stay = 1-home-away
        mean = speed*duration
        weight = np.exp(-mean)
        result = mass*weight
        for k in range(1, 121):
            jump = mass*stay
            jump[:, 1:] += mass[:, :-1]*home[:, :-1]
            jump[:, :-1] += mass[:, 1:]*away[:, 1:]
            mass = jump
            weight *= mean/k
            result += weight*mass
            if k > mean.max() and weight.max() < 1e-14:
                break
        if not np.allclose(result.sum(axis=1), 1, rtol=0, atol=1e-11):
            raise ValueError("Unresolved probability mass")
        mass = result
    return mass[:, CENTRE+1:].sum(axis=1) + .5*mass[:, CENTRE]


def forecasts(root, alternate=False):
    frame, hours, counts, valid = load(root, alternate)
    rates, ready = estimate(frame, hours, counts, valid)
    batch = rates.reshape(-1, 2, 5, 2)
    raw = np.concatenate([simulate(batch[i:i+2048]) for i in range(0, len(batch), 2048)])
    raw = raw.reshape(len(frame), -1)
    raw[~ready] = frame.likelihood.to_numpy()[~ready, None]
    frame[NAMES] = raw
    frame["ready"] = ready
    z = logit(raw)
    for key in BASES:
        inputs = {name:(z[:, [i]]-logit(frame[key].to_numpy()[:, None])) for i, name in enumerate(NAMES)}
        inputs["contrasts"] = z[:, 1:]-z[:, :1]
        fitted = evaluate(frame[KEYS].assign(likelihood=frame[key]), inputs, ready)
        frame = frame.join(fitted[list(inputs)].add_prefix(key+"_"), validate="one_to_one")
    return frame


def run(root, dest):
    frame = forecasts(root)
    other = forecasts(root, alternate=True)
    pd.testing.assert_index_equal(frame.index, other.index)
    methods = NAMES+["contrasts"]
    keys = [*NAMES, *(k+"_"+name for k in BASES for name in methods)]
    a, b = frame[keys], other[keys]
    differences = dict(max_change=(a-b).abs().max().to_dict(),
                       flips=(a.ge(.5) != b.ge(.5)).sum().to_dict())
    print("Alternative source flips", sum(differences["flips"].values()), flush=True)
    # Use one family for raw probabilities and learned offsets to all starting points.
    frame["raw"] = frame.likelihood
    for key in NAMES:
        frame["raw_"+key] = frame.pop(key)
    report = audit(frame, BASES+["raw"], {k:methods for k in BASES} | {"raw":NAMES})
    report["source_check"] = differences
    dest.mkdir(exist_ok=False)
    frame.to_csv(dest/"predictions.csv.gz", compression={"method":"gzip", "mtime":0})
    (dest/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
