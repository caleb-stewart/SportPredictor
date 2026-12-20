"""Replay NHL winners with strictly prior shot histories. Research only."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from scripts.nhl_consensus_replay import checked
from scripts.nhl_ice_time import report
from scripts.nhl_regulation import load

FILES = {
    2015: "718721085d5db9fb38c8527021081e6697be1399ce9fcb6237cf7c6075a86b37",
    2016: "9348de6eccf42468879709e260fc6c81d1db2c6b4aec0249180a14e0554adddf",
    2017: "ab44335541aa73889426533bd996172311c7742318a14caa908e1aab8db8257d",
    2018: "017aec02cfdf2a7452ea94585cae79e81d09f02235dc9ea08532288c7ec2a333",
    2019: "0ca5cbbd79b12e23f5080d37404ddae2e7766537556d6065b57a89a60dbef63e",
    2020: "0208d43bd85e1eda547349dce4559988568e4445709d78621d1b90754e7d99e3",
    2021: "f18506f384041d5c1ee8e2e0ec78c21cbdd5ac51e586cc115850b68605dd8b2d",
    2022: "3eed5f66978468724a22c03ee3aeefdc0a9858cb673808b7b3aaa5b63e6fe017",
    2023: "f28710f668baaa65756edd49e832ef96c835c2335ee6b955c18649403d6e6367",
    2024: "0b0a1de7eec3ac62130ebb6da85020ef11a70be6307fafcb6b7b8963d3eb32be",
    2025: "7863a4fc86ae226809d3272f40d1793946050759b862aa957b8459f6157b0f19",
    2026: "64127a6bd31510567913226368c4f3438bd7eb071169eb1ddd21feb777b63db1",
}
ALIASES = {"N.J": "NJD", "S.J": "SJS", "L.A": "LAK", "T.B": "TBL"}
FIELDS = ("season game_id id homeTeamCode awayTeamCode teamCode homeTeamGoals awayTeamGoals "
          "isHomeTeam goal period homeSkatersOnIce awaySkatersOnIce shotDistance shotAngle "
          "shotRebound homeEmptyNet awayEmptyNet shotOnEmptyNet").split()


def audited(shots, games):
    """Return only complete matching boxes for updating subsequent games."""
    x = shots[shots.game_id.isin(games.index)].copy()
    home = x.isHomeTeam.eq(1)
    invalid = (x.isna().any(axis=1) | x.duplicated(["game_id", "id"], keep=False)
               | ~x.isHomeTeam.isin([0, 1]) | ~x.goal.isin([0, 1])
               | x.teamCode.ne(x.homeTeamCode.where(home, x.awayTeamCode)))
    for side, mask in (("home", home), ("away", ~home)):
        team = x[side + "TeamCode"].replace(ALIASES)
        goals = x.goal * mask
        already = goals.groupby(x.game_id).cumsum() - goals
        final = games[side + "_score"] - (games.period_ending.eq("SO") & games.winning_team.eq(games[side + "_team"]))
        invalid |= (team.ne(x.game_id.map(games[side + "_team"]))
                    | already.ne(x[side + "TeamGoals"])
                    | goals.groupby(x.game_id).transform("sum").ne(x.game_id.map(final)))
    valid = x.loc[~x.game_id.isin(x.loc[invalid, "game_id"])]
    return valid.loc[valid.period.between(1, 3) & valid.homeEmptyNet.eq(0)
                     & valid.awayEmptyNet.eq(0) & valid.shotOnEmptyNet.eq(0)
                     & valid.homeSkatersOnIce.between(3, 5) & valid.awaySkatersOnIce.between(3, 5)].copy()


def design(x):
    diff = (x.homeSkatersOnIce - x.awaySkatersOnIce) * (2*x.isHomeTeam - 1)
    d, a = x.shotDistance / 30, x.shotAngle.abs() / 45
    return np.column_stack([d, a, d*d, a*a, d*a, x.shotRebound, diff.gt(0), diff.lt(0)])


def summarize(x, value):
    """Per-team chances created. Each row contributes only after that game date."""
    five = x.homeSkatersOnIce.eq(5) & x.awaySkatersOnIce.eq(5)
    margin = (x.homeTeamGoals - x.awayTeamGoals) * (2*x.isHomeTeam - 1)
    level = x.homeSkatersOnIce.eq(x.awaySkatersOnIce)
    advantage = (x.homeSkatersOnIce - x.awaySkatersOnIce) * (2*x.isHomeTeam - 1)
    masks = {
        "close_tied": five & margin.eq(0), "close_early": five & margin.abs().le(1) & x.period.le(2),
        "state_lead": five & margin.gt(0), "state_behind": five & margin.lt(0),
        "state_late": five & margin.abs().le(1) & x.period.eq(3),
        "finish_even": level, "finish_power": advantage.gt(0), "finish_short": advantage.lt(0),
        "style_inside": five & x.shotDistance.lt(20), "style_outside": five & x.shotDistance.ge(20),
        "style_rebound": five & x.shotRebound.eq(1), "style_power": advantage.gt(0),
    }
    data = {}
    for key, mask in masks.items():
        data[key] = mask * value
        if key.startswith("close"):
            data[key + "_volume"] = mask.astype(float)
        if key.startswith("finish"):
            data[key + "_residual"] = mask * (x.goal - value)
    return pd.DataFrame(data).groupby([x.game_id, x.isHomeTeam]).sum().unstack(fill_value=0)


def boxes(root, games, aggregate=summarize, extra=(), *, extension=None):
    rows, labels, history, audit = [], [], [], {}
    for year, digest in FILES.items():
        group = games[games.year.eq(year)]
        path = checked(root / f"research/nhl-shots/shots_{year}.zip", digest)
        raw = pd.read_csv(path, usecols=[*FIELDS, *extra])
        if not raw.season.eq(year).all():
            raise ValueError("Wrong season")
        raw.game_id += year * 1000000
        if year == 2026 and extension is not None:
            if extension.game_id.isin(raw.game_id).any() or not extension.season.eq(year).all():
                raise ValueError("Invalid additional shots")
            raw = pd.concat([raw, extension[raw.columns]], ignore_index=True)
        x = audited(raw.drop(columns=list(extra)), group)
        for field in extra:
            x[field] = raw.loc[x.index, field]
        matrix = design(x)
        if not np.isfinite(matrix).all() or len(x) == 0:
            raise ValueError("Invalid shot data")
        if rows:
            fit = LogisticRegression(max_iter=200).fit(np.vstack(rows), np.concatenate(labels))
            if fit.n_iter_[0] >= fit.max_iter:
                raise ValueError("Shot model did not converge")
            history.append(aggregate(x, fit.predict_proba(matrix)[:, 1]))
        rows.append(matrix)
        labels.append(x.goal.to_numpy())
        audit[year] = dict(observed=int(raw.game_id.isin(group.index).sum()), usable=len(x),
                           skipped=group.index.difference(x.game_id).tolist())
        print(year, len(x), "shots, skipped games", len(audit[year]["skipped"]), flush=True)
    return pd.concat(history, verify_integrity=True), audit


def histories(games, history, groups=("close", "state", "finish", "style")):
    if (not games.game_date.is_monotonic_increasing or games.index.has_duplicates
            or not history.index.is_unique or not history.index.isin(games.index).all()
            or not np.isfinite(history.values).all()):
        raise ValueError("Expected ordered games and unique, complete shot summaries")
    teams = pd.Index(pd.unique(pd.concat([games.home_team_id, games.away_team_id])))
    home, away = [teams.get_indexer(games[s + "_team_id"]) for s in ("home", "away")]
    by_side = [history.xs(side, axis=1, level=1).reindex(games.index, fill_value=0) for side in (1, 0)]
    pd.testing.assert_index_equal(by_side[0].columns, by_side[1].columns)
    names = by_side[0].columns
    hbox, abox = [v.to_numpy() for v in by_side]
    valid = games.index.isin(history.index)
    years = games.year.to_numpy()
    # Each team tracks chances for and against at each half-life.
    state = np.zeros((len(teams), 2, 2, len(names)))
    weight = np.zeros((len(teams), 2, 1, 1))
    decay = .5 ** (1 / np.array([10., 40.])[:, None, None])
    counts = np.zeros(len(teams))
    enough = np.zeros(len(games), bool)
    prior = np.zeros((len(games), 2, 2, 2, len(names)))
    previous = None
    for ix in games.groupby("game_date", sort=False).indices.values():
        h, a = home[ix], away[ix]
        if len(np.unique(np.r_[h, a])) != 2 * len(h):
            raise ValueError("Team scheduled twice on one date")
        if previous is not None and years[ix[0]] != previous:
            state *= .5
            weight *= .5
        previous = years[ix[0]]
        enough[ix] = (counts[h] >= 5) & (counts[a] >= 5)
        for side, ids in enumerate((h, a)):
            prior[ix, side] = state[ids] / np.maximum(weight[ids], 1)
        j = ix[valid[ix]]
        for ids, attack, allowed in ((home[j], hbox, abox), (away[j], abox, hbox)):
            state[ids] = decay * state[ids] + np.stack([attack[j], allowed[j]], axis=1)[:, None]
            weight[ids] = decay * weight[ids] + 1
            counts[ids] += 1
    inputs = {}
    for group in groups:
        values = prior[..., names.str.startswith(group + "_")]
        delta = values[:, 0] - values[:, 1]
        if group == "style":
            match = (values[:, 0, :, 0] * values[:, 1, :, 1]
                     - values[:, 1, :, 0] * values[:, 0, :, 1])
            delta = np.concatenate([delta, match[:, :, None]], axis=2)
        inputs[group] = delta.reshape(len(games), -1)
    inputs["combined"] = np.hstack(list(inputs.values()))
    return inputs, enough


def run(root, dest):
    games = load(root)
    history, audit = boxes(root, games)
    inputs, enough = histories(games, history)
    report(games, inputs, enough, dict(files=FILES, audit=audit), dest)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.root, args.dest)
