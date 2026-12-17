"""Compare sharing coefficients between leagues with matched independent fits."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.forecast_audit import KEYS
from scripts.offseason_replay import verify
from scripts.rating_lab import analyze, load, save
from services.elo_paths import paths
from services.hockey_season import SEASON, season_features
from services.hockey_v4 import BASE, FORM, NET, SPECIAL, XG
from services.schedule_strength import CONTEXT, adjusted

OPTIONAL = {"nhl": XG + NET, "whl": SPECIAL}
ARMS = {
    "standard": BASE + FORM,
    "slow": ["k10", *BASE[1:], *FORM],
    "linked": CONTEXT + BASE[3:] + FORM,
    "season": BASE + SEASON,
}
POLICIES = ("separate", "shared", "partial", "schedule")


def design(shared, local, league, policy):
    """Common slope and signed league contrast with fixed own-league penalty."""
    if policy not in POLICIES:
        raise ValueError("Unknown policy")
    contrast = np.ones(shared.shape[1])
    if policy == "shared":
        contrast[:] = 0
    if policy == "partial":
        contrast[:] = 0.12
    if policy == "schedule":
        contrast[shared.columns.isin(BASE[3:])] = 0
    z = shared.to_numpy() / np.sqrt(1 + contrast**2)
    # Unshared arms correspond to orthogonal blocks, one for each league.
    nhl = league == "nhl"
    return np.column_stack(
        [
            z,
            z * contrast * (1 if nhl else -1),
            local,
            4.0 * np.full(len(z), nhl),
            4.0 * np.full(len(z), not nhl),
        ]
    )


def compare(frames, cols, year):
    matrices = {p: {} for p in POLICIES}
    labels = []
    for league, frame in frames.items():
        train = frame.year < year
        test = frame.year == year
        if (
            not train.any()
            or not test.any()
            or frame.loc[train, "game_date"].max()
            >= min(x.loc[x.year == year, "game_date"].min() for x in frames.values())
        ):
            raise ValueError("Invalid joint training window")
        labels.append(frame.loc[train, "home_win"].to_numpy())
        both = frame[train | test]
        shared = StandardScaler().fit(frame.loc[train, cols])
        x = pd.DataFrame(shared.transform(both[cols]), columns=cols)
        extra = OPTIONAL[league]
        local = StandardScaler().fit(frame.loc[train, extra]).transform(both[extra])
        optional = np.zeros((len(both), len(XG + NET + SPECIAL)))
        optional[:, [list(XG + NET + SPECIAL).index(k) for k in extra]] = local
        for policy in POLICIES:
            d = design(x, optional, league, policy)
            matrices[policy][league] = (d[both.year < year], d[both.year == year])
    result = {l: {} for l in frames}
    for policy, inputs in matrices.items():
        model = LogisticRegression(fit_intercept=False, C=0.1, tol=1e-9, max_iter=1000)
        model.fit(np.vstack([mat[0] for mat in inputs.values()]), np.concatenate(labels))
        for league, (train, test) in inputs.items():
            probs = model.predict_proba(test)[:, 1]
            if policy == "separate":
                own = model.__class__(**model.get_params()).fit(train, labels[list(frames).index(league)])
                np.testing.assert_allclose(probs, own.predict_proba(test)[:, 1], atol=1e-5, rtol=0)
            result[league][policy] = probs
    return result


def run(root, dest):
    manifest = verify(root)
    frames = {}
    outputs = {}
    for league in OPTIONAL:
        bundle, x, ref = load(root, league)
        games = bundle["games"]
        frames[league] = (
            x.join(paths(games, {"k10": (10, 0.5)})).join(adjusted(games)).join(season_features(games))
        )
        outputs[league] = ref[KEYS + ["v4"]].copy()
    for year in range(2015, 2027):
        for arm, cols in ARMS.items():
            for league, models in compare(frames, cols, year).items():
                table = outputs[league]
                for kind, probability in models.items():
                    table.loc[table.year == year, arm + "_" + kind] = probability
    dest.mkdir(exist_ok=False, parents=True)
    report = {}
    for league, data in outputs.items():
        report[league] = analyze(data)
        report[league]["credit"] = "NHL, MoneyPuck.com, Western Hockey League and HockeyTech"
        data.to_csv(dest / f"{league}.csv.gz", compression={"method": "gzip", "mtime": 0})
        print(league, report[league]["choice"], flush=True)
    save(dest, manifest, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root, args.dest)
