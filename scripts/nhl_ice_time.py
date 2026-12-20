"""Estimate game-level effects of earlier player deployments. No live writes."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import Ridge

from scripts.forecast_audit import simultaneous
from scripts.nhl_consensus_replay import HASHES, checked
from scripts.release_nhl import ARCHIVE
from scripts.train_hockey_v4 import scores

FILES = {
    "player_box.parquet": "0ac50738ebba93c6c3742b230d519b73eb757e26ab172e04cd7ec00037cbece7",
    "skaters-2023.zip": "57696178fd687f55cb9721b3702d1b938412309d68027e68623199cd2c3d8aeb",
    "goalies-2023.zip": "1f546eafcf9a8ecdcc84ef45eb932f3e79a2d300ba89cc5e02a6199f67f935bf",
}
WINDOWS = (4, 12, 36)


def players(folder):
    fields = ["game_id", "game_date", "team", "teamloc", "player_id", "position", "toi"]
    boxes = pd.read_parquet(checked(folder / "player_box.parquet", FILES["player_box.parquet"]), columns=fields)
    parts = boxes.pop("toi").str.split(":", expand=True).astype(int)
    if not parts[1].between(0, 59).all():
        raise ValueError("Invalid ice time")
    boxes["seconds"] = parts[0] * 60 + parts[1]
    frames = [boxes]
    for source in ("skaters-2023.zip", "goalies-2023.zip"):
        subset = pd.read_csv(checked(folder / source, FILES[source]),
                             usecols=["gameId", "gameDate", "playerId", "playerTeam", "home_or_away",
                                      "position", "icetime", "situation"])
        subset = subset[subset.situation == "all"]
        frames.append(pd.DataFrame({
            "game_id": subset.gameId, "player_id": subset.playerId, "team": subset.playerTeam,
            "teamloc": subset.home_or_away.str.lower(), "position": subset.position, "seconds": subset.icetime,
            "game_date": pd.to_datetime(subset.gameDate, format="%Y%m%d").dt.strftime("%Y-%m-%d"),
        }))
    return pd.concat(frames, ignore_index=True)


def matrices(games, records, *, player_ids=None):
    rows = records[records.game_id.isin(games.index)].copy()
    if rows.duplicated(["game_id", "player_id"]).any() or not rows.teamloc.isin(["home", "away"]).all():
        raise ValueError("Ambiguous player record")
    rows["goalie"] = rows.position == "G"
    totals = rows.groupby(["game_id", "teamloc", "goalie"]).seconds.transform("sum")
    valid = rows.game_date.str.removesuffix(" 00:00:00").eq(rows.game_id.map(games.game_date.dt.strftime("%Y-%m-%d")))
    for side in ("home", "away"):
        valid &= (rows.teamloc != side) | (rows.team == rows.game_id.map(games[side + "_team"]))
    valid &= rows.seconds.between(0, 3960) & np.where(
        rows.goalie, totals.between(2700, 3960), totals.between(14500, 20100)
    )
    complete = rows.drop_duplicates(["game_id", "teamloc", "goalie"]).groupby("game_id").size().eq(4)
    good = complete & valid.groupby(rows.game_id).all()
    rows["share"] = rows.seconds / totals * np.where(rows.goalie, .65, 5.)
    rows = rows[rows.game_id.isin(good.index[good]) & (rows.seconds > 0)]
    groups = {}
    for name, subset in [("skater", rows[~rows.goalie]), ("goalie", rows[rows.goalie])]:
        ids = pd.Index(subset.player_id.unique())
        if player_ids is not None:
            player_ids[name] = ids
        groups[name] = []
        for side in ("home", "away"):
            f = subset[subset.teamloc == side]
            groups[name].append(sparse.csr_matrix(
                (f.share, (games.index.get_indexer(f.game_id), ids.get_indexer(f.player_id))),
                shape=(len(games), len(ids))))
    ids = pd.Index(pd.unique(pd.concat([games.home_team_id, games.away_team_id])))
    groups["team"] = [sparse.csr_matrix(
        (np.full(len(games), .5), (np.arange(len(games)), ids.get_indexer(games[side + "_team_id"]))),
        shape=(len(games), len(ids))) for side in ("home", "away")]
    return groups, good.reindex(games.index, fill_value=False).to_numpy()


def windows(games, valid):
    # Only the earlier records of each scheduled team contribute to its projection.
    if not games.game_date.is_monotonic_increasing or games.index.has_duplicates:
        raise ValueError("Invalid game order")
    lookup = defaultdict(list)
    keys = defaultdict(list)
    enough = np.zeros(len(games), dtype=bool)
    for i, game in enumerate(games.itertuples()):
        eligible = True
        for side, club in enumerate((game.home_team_id, game.away_team_id)):
            history = lookup[(game.year, club)]
            eligible &= len(history) >= 3
            if history and history[-1][2] >= game.game_date:
                raise ValueError("Ambiguous game order")
            for n in WINDOWS:
                subset = history[-n:]
                for j, at, _ in subset:
                    keys[n, at].append((i, j, (1 - 2*side) / len(subset)))
            if valid[i]:
                history.append((i, side, game.game_date))
        enough[i] = eligible
    return {key: sparse.csr_matrix((w, (i, j)), shape=(len(games), len(games)))
            for key, data in keys.items() for i, j, w in [zip(*data)]}, enough


def effects(games, groups, valid):
    lookup, enough = windows(games, valid)
    design = sparse.hstack([h - a for h, a in groups.values()], format="csr")
    projected = {(name, n): (lookup[n, 0] @ h + lookup[n, 1] @ a)
                 for name, (h, a) in groups.items() if name != "team" for n in WINDOWS}
    projected["team", 0] = groups["team"][0] - groups["team"][1]
    # The expected goals model is a secondary endpoint, distinct from actual goal margin.
    targets = np.column_stack([games.home_score - games.away_score, games.xg_for - games.xg_against,
                               (games.home_score > games.away_score).astype(float)])
    usable = valid & np.isfinite(targets).all(axis=1)
    output = {k: np.zeros((len(games), 3)) for k in projected}
    for month, ix in games.groupby(games.game_date.dt.to_period("M")).indices.items():
        if month.year < 2015:
            continue
        age = (month.start_time - games.game_date).dt.days.to_numpy()
        hist = usable & (age > 0) & (age <= 1095)
        if hist.sum() < 500:
            continue
        fit = Ridge(alpha=24., solver="lsqr", tol=1e-7).fit(
            design[hist], targets[hist], sample_weight=0.5**(age[hist]/365))
        pos = 0
        for name, (h, _) in groups.items():
            coefficients = fit.coef_[:, pos:pos+h.shape[1]].T
            pos += h.shape[1]
            for k in projected:
                if k[0] == name:
                    output[k][ix] = projected[k][ix] @ coefficients
    return {k: pd.DataFrame(v, index=games.index) for k, v in output.items()}, enough


def correction(training, test, base, outcomes):
    # Fit offsets on completed seasons. No intercept or scaling learned from target rows.
    scale = np.maximum(training.std(axis=0), .00001)
    x = training / scale
    z = logit(base)

    def objective(coef):
        value = z + x @ coef
        return (np.logaddexp(0, value).sum() - outcomes @ value + 100 * (coef @ coef),
                x.T @ (expit(value) - outcomes) + 200 * coef)

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError(fit.message)
    return (test / scale) @ fit.x


def evaluate(frame, features, enough):
    baseline = frame.likelihood.to_numpy()
    labels = frame.home_win.to_numpy()
    for name, matrix in features.items():
        p = baseline.copy()
        for year in sorted(frame.year.unique()):
            train = (frame.year < year).to_numpy() & enough
            test = (frame.year == year).to_numpy() & enough
            if train.sum() < 500 or not test.any():
                continue
            delta = correction(matrix[train], matrix[test], baseline[train], labels[train])
            p[test] = expit(logit(p[test]) + delta)
        frame[name] = p
    return frame


def run(root, dest):
    folder = root / "research/pregame-prices"
    frame = pd.read_csv(checked(root / "research/online-01/nhl.csv.gz", ARCHIVE), parse_dates=["game_date"])
    frame = frame.set_index("game_id", verify_integrity=True)
    games = pd.read_parquet(checked(folder / "games.parquet", HASHES["games"]))
    games = games[(games.game_id // 10000 % 100 == 2) & (games.game_date <= "2026-12-14")].copy()
    games["year"] = games.game_id // 1000000
    games["game_date"] = pd.to_datetime(games.game_date)
    games = games.sort_values(["game_date", "game_id"]).set_index("game_id", verify_integrity=True)
    cols = ["year", "game_date", "home_team_id", "away_team_id"]
    if set(games.index[games.year >= 2015]) != set(frame.index):
        raise ValueError("Unmatched games")
    pd.testing.assert_frame_equal(frame[cols], games.loc[frame.index, cols])
    final = games.loc[frame.index]
    if (not ((final.home_score > final.away_score) == frame.home_win).all()
            or final[["home_score", "away_score"]].isna().any().any()
            or final.home_score.eq(final.away_score).any()):
        raise ValueError("Inconsistent game results")
    groups, valid = matrices(games, players(folder))
    print("Usable player boxes", valid.sum(), len(games), flush=True)
    values, enough = effects(games, groups, valid)
    def feature(name, n):
        return values[name, n].loc[frame.index].to_numpy()
    short, medium, prior = [feature("skater", n) for n in WINDOWS]
    gshort, gmedium, gprior = [feature("goalie", n) for n in WINDOWS]
    team = feature("team", 0)
    inputs = {
        "players": np.hstack([short, medium]),
        "goalies": np.hstack([gshort, gmedium]),
        "change": np.hstack([short - prior, medium - prior, gshort - gprior]),
        "total": np.hstack([medium + gmedium + team, short + gshort + team]),
        "joint": np.hstack([team, short, medium, prior, gshort, gmedium, gprior]),
    }
    enough = enough[games.index.get_indexer(frame.index)]
    result = {"valid": int(valid.sum()), "inputs": FILES}
    report(frame, inputs, enough, result, dest)


def report(frame, inputs, enough, result, dest):
    frame = evaluate(frame, inputs, enough)
    summarize_predictions(frame, list(inputs), enough, result, dest)


def summarize_predictions(frame, inputs, enough, result, dest, *, periods=None):
    frame["eligible"] = enough
    for label, a, b in periods or [("screen", 2018, 2021), ("check", 2022, 2024), ("recent", 2025, 2026),
                        ("2025", 2025, 2025), ("2026", 2026, 2026)]:
        group = frame[frame.year.between(a, b)]
        stats = scores(group, ["likelihood", *inputs])
        if label == "screen":
            base = stats["likelihood"]
            options = [k for k in inputs if all(stats[k][m] < base[m] for m in ("log_loss", "brier"))
                       and stats[k]["correct"] >= base["correct"]]
            result["choice"] = min(options, key=lambda k: (-stats[k]["correct"], stats[k]["log_loss"], k),
                                   default="likelihood")
        result[label] = dict(scores=stats, eligible=int(group.eligible.sum()),
                             intervals=simultaneous(group, "likelihood", list(inputs)))
        print(label, len(group), int(group.eligible.sum()), result["choice"],
              {k: (v['correct'], round(v['log_loss'], 6)) for k, v in stats.items()}, flush=True)
    dest.mkdir(parents=True, exist_ok=False)
    frame.to_csv(dest / "predictions.csv.gz", compression={"method": "gzip", "mtime": 0})
    (dest / "metrics.json").write_text(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
