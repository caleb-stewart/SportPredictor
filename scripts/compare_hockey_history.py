"""Offline season-boundary replays. All picks use only earlier game dates."""

from __future__ import annotations

import argparse
import datetime as dt
from collections import defaultdict, deque
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from services.context_features import build_context_feature_map
from services.trainer import TrainerConfig, compute_metrics, fit_stack
from services.training_dataset import DbConfig
from services.training_features import BASE_METRICS, K_VALUES, build_pairwise_features


def clean_games(frame):
    games = frame.reset_index(drop=True).copy()
    games["game_date"] = pd.to_datetime(games.game_date)
    games["year"] = games.game_date.dt.year - (games.game_date.dt.month < 7).astype(int)
    if (
        games.league_id.nunique() != 1
        or games.game_id.duplicated().any()
        or games.home_goal_count.eq(games.away_goal_count).any()
        or games.home_team_id.eq(games.away_team_id).any()
        or games[
            [
                "game_date",
                "game_id",
                "season_id",
                "home_team_id",
                "away_team_id",
                "home_goal_count",
                "away_goal_count",
                "home_shots_on_goal_total",
                "away_shots_on_goal_total",
            ]
        ]
        .isna()
        .any()
        .any()
    ):
        raise ValueError("Expected distinct, decided games from one league")
    # Do not infer game order from identifiers for teams listed twice on a date.
    teams = pd.concat(
        [
            games[["game_date", f"{side}_team_id"]].rename(columns={f"{side}_team_id": "team"})
            for side in ("home", "away")
        ]
    )
    bad = teams[teams.duplicated(keep=False)].index
    games = games.drop(index=bad).sort_values(["game_date", "game_id"]).reset_index(drop=True)
    games["home_win"] = (games.home_goal_count > games.away_goal_count).astype(int)
    return games


def stack_rows(games):
    """Recompute V3 pregame features at the precision of the rolling table."""
    stats = ["goal_count", "shots_on_goal_total", "power_play_percentage", "faceoff_win_percentage"]
    metrics = ["goals_diff", "sog_diff", "ppp_diff", "fowp_diff"]
    precision = [Decimal("0.01"), Decimal("0.01"), Decimal("0.0001"), Decimal("0.0001")]
    history = defaultdict(lambda: deque(maxlen=max(K_VALUES)))
    ctx = build_context_feature_map(games)
    rows = []

    def averages(prior, k):
        values = {}
        columns = list(zip(*list(prior)[-k:]))
        for i in range(len(stats)):
            ours, theirs = columns[2 * i : 2 * i + 2]
            for_avg, against_avg = sum(ours) / k, sum(theirs) / k
            for key, value in (
                (BASE_METRICS[i * 2], for_avg),
                (BASE_METRICS[i * 2 + 1], against_avg),
                (metrics[i], for_avg - against_avg),
            ):
                values[key] = float(Decimal(str(value)).quantize(precision[i], rounding=ROUND_HALF_UP))
        return values

    for game in games.itertuples():
        home, away = history[game.home_team_id], history[game.away_team_id]
        for k in K_VALUES:
            if min(len(home), len(away)) < k:
                continue
            row = {
                key: getattr(game, key)
                for key in (
                    "game_id",
                    "game_date",
                    "season_id",
                    "home_team_id",
                    "away_team_id",
                    "home_win",
                    "home_goal_count",
                    "away_goal_count",
                )
            }
            row.update(ctx[game.game_id], k_value=k)
            row.update(build_pairwise_features(averages(home, k), averages(away, k)))
            for key in ("goals_diff", "sog_diff"):
                row[f"strength_adjusted_{key}"] = row[f"{key}_diff"] - row["elo_diff_pre"] / 400
            rows.append(row)
        for team, sides in ((home, ("home", "away")), (away, ("away", "home"))):
            team.append([float(getattr(game, f"{side}_{stat}")) for stat in stats for side in sides])
    return pd.DataFrame(rows)


def stack_replay(games, league, years):
    config = TrainerConfig(
        output_root=Path("."),
        model_version=None,
        no_promote=True,
        export_dataset_path=None,
        min_accuracy=0.6,
        min_season_accuracy=0.55,
        min_season_games=100,
        base_oof_splits=5,
        meta_cv_splits=5,
        min_train_size=600,
        db=DbConfig(),
        league_code=league,
    )
    rows = stack_rows(games)
    output = []
    for year in years:
        start = dt.date(year, 7, 1)
        sample = rows[rows.game_date < pd.Timestamp(year + 1, 7, 1)]
        target = sample[(sample.k_value == max(K_VALUES)) & (sample.game_date >= pd.Timestamp(start))]
        target = target.sort_values(["game_date", "game_id"]).set_index("game_id")
        _, metrics, probs = fit_stack(sample, config, holdout_start=start, run_challengers=False)
        print(league, games.year.min(), year, metrics["splits"], metrics["chosen_model"], flush=True)
        if len(probs) != len(target):
            raise ValueError("Unexpected mismatch in V3 rolling coverage")
        output.append(pd.Series(probs, index=target.index))
    return pd.concat(output)


def load_games(directory, league):
    db = pd.read_csv(directory / "games.csv")
    db = db[db.league_id == {"whl": 1, "nhl": 4}[league]]
    if league == "whl":
        return clean_games(db), clean_games(db)
    archive = pd.concat([pd.read_csv(p) for p in sorted(directory.glob("nhl-????.csv"))])
    check = archive.merge(db, on="game_id", suffixes=("_archive", "_db"))
    for col in ("game_date", "home_team_id", "away_team_id", "home_goal_count", "away_goal_count"):
        if not check[f"{col}_archive"].equals(check[f"{col}_db"]):
            raise ValueError(f"Archive differs from stored result: {col}")
    extra = archive[~archive.game_id.isin(db.game_id)]
    return clean_games(db), clean_games(pd.concat([db, extra], ignore_index=True))


def run_stacks(directory, league, years):
    db, full = load_games(directory, league)
    samples = (
        {
            "current": db,
            "expanded": clean_games(
                pd.concat(
                    [db, full[full.year.isin([2021, 2022]) & ~full.game_id.isin(db.game_id)]],
                    ignore_index=True,
                )
            ),
            "continuous": full[full.year >= 2021].reset_index(drop=True),
        }
        if league == "nhl"
        else {"current": full[full.year >= 2022].reset_index(drop=True), "expanded": full}
    )
    for label, games in samples.items():
        stack_replay(games, league, years).rename("v3_" + label).to_csv(directory / f"{league}-{label}.csv")


def rating_rows(games):
    """Online opponent-adjusted margins, offseason regression and short rest."""

    states = defaultdict(lambda: np.zeros(3))
    dates = defaultdict(lambda: deque(maxlen=4))
    season = None
    features = []
    for game in games.itertuples():
        if season != game.year:
            for state in states.values():
                state *= 0.5
            season = game.year
        h, a = game.home_team_id, game.away_team_id
        day = game.game_date.toordinal()
        rest = [min(5, day - dates[t][-1]) if dates[t] else 5 for t in (h, a)]
        load = [sum(day - d <= 5 for d in dates[t]) for t in (h, a)]
        win, goals, shots = states[h] - states[a]
        features.append(
            (win, goals, shots, rest[0] - rest[1], int(rest[0] == 1) - int(rest[1] == 1), load[0] - load[1])
        )

        # Update both teams only after taking the pregame snapshot.
        expected = 1 / (1 + 10 ** (-(win + 35) / 400))
        gd = np.clip(game.home_goal_count - game.away_goal_count, -4, 4)
        sd = np.clip(game.home_shots_on_goal_total - game.away_shots_on_goal_total, -22, 22)
        change = np.array(
            [20 * (game.home_win - expected), 0.035 * (gd - 0.25 - goals), 0.055 * (sd - 1.5 - shots)]
        )
        states[h] += change
        states[a] -= change
        dates[h].append(day)
        dates[a].append(day)
    return np.asarray(features)


def ratings_replay(games, years):
    from services.trainer import build_base_estimator

    features = rating_rows(games)
    out = []
    for year in years:
        train = games.year < year
        test = games.year == year
        model = build_base_estimator()
        model.fit(features[train], games.home_win[train])
        p = model.predict_proba(features[test])[:, 1]
        out.append(pd.Series(p, index=games.game_id[test]))
    return pd.concat(out)


def paired_interval(frame, reference, candidate):
    """Resample calendar weeks together so competing picks stay paired."""

    def hits(col):
        return (frame[col].ge(0.5) == frame.home_win).astype(int)

    delta = hits(candidate) - hits(reference)
    blocks = delta.groupby(frame.game_date.dt.to_period("W")).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(42)
    totals = blocks[rng.integers(len(blocks), size=(5000, len(blocks)))].sum(axis=1)
    lo, hi = np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975])
    return {"delta": int(delta.sum()), "low": float(lo), "high": float(hi)}


def report(directory, league, years):
    db, games = load_games(directory, league)
    target = games[games.year.isin(years)].set_index("game_id")[["year", "game_date", "home_win"]]
    elo = build_context_feature_map(games)
    target["elo"] = [elo[i]["elo_expected_home_prob"] for i in target.index]
    target["home"] = 1.0
    recent = db if league == "nhl" else games[games.year >= 2022]
    target["ratings_recent"] = ratings_replay(recent, years)
    target["ratings_2021"] = ratings_replay(games[games.year >= 2021], years)
    target["ratings_long"] = ratings_replay(games, years)
    for label in ["current", "expanded", "continuous"] if league == "nhl" else ["current", "expanded"]:
        pred = pd.read_csv(directory / f"{league}-{label}.csv", index_col="game_id").iloc[:, 0]
        target[f"v3_{label}"] = pred
    if target["ratings_long"].isna().any():
        raise ValueError("Missing rating predictions")
    target.to_csv(directory / f"{league}-picks.csv")
    for name, group in [("all", target), *target.groupby("year")]:
        prob = group.ratings_long
        selected = (prob >= 0.60) | (prob <= 0.40)
        correct = prob.ge(0.5) == group.home_win
        print(
            "Ratings",
            name,
            "all",
            correct.sum(),
            len(group),
            "at least 60%",
            correct[selected].sum(),
            selected.sum(),
        )
    common = target.dropna()
    print(league, len(common), "of", len(target))
    for name, group in [("all", common), *common.groupby("year")]:
        print(name, len(group))
        for col in group.columns[3:]:
            scores = compute_metrics(group.home_win.values, group[col].values)
            print(
                col,
                round(scores.accuracy * len(group)),
                round(100 * scores.accuracy, 2),
                round(scores.log_loss, 4) if col != "home" else "-",
                round(scores.brier, 4) if col != "home" else "-",
            )
    for first, second in [
        ("v3_current", "v3_expanded"),
        ("ratings_recent", "ratings_long"),
        ("v3_current", "ratings_long"),
        ("elo", "ratings_long"),
    ]:
        print(first, second, paired_interval(common, first, second))


def long_replay(directory, league, years):
    """Measure the benefit of longer history across many separate season starts."""
    _, games = load_games(directory, league)
    if not set(range(min(years) - 3, max(years) + 1)).issubset(games.year):
        raise ValueError("Missing seasons for long replay")
    target = games[games.year.isin(years)].set_index("game_id")[["year", "game_date", "home_win"]]
    target["long"] = ratings_replay(games, years)
    target["three"] = pd.concat(
        [ratings_replay(games[games.year.between(year - 3, year)], [year]) for year in years]
    )
    if target.isna().any().any():
        raise ValueError("Incomplete ratings replay")
    target.to_csv(directory / f"{league}-long-replay.csv")
    print("Long replay", league, len(target), paired_interval(target, "three", "long"))
    for col in ["three", "long"]:
        print(col, compute_metrics(target.home_win.values, target[col].values))
        hits = target[col].ge(0.5) == target.home_win
        print(hits.groupby(target.year).agg(["size", "sum", "mean"]))
        confident = (target[col] >= 0.60) | (target[col] <= 0.40)
        print("At least 60% model probability", confident.sum(), hits[confident].mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--league", choices=["whl", "nhl"], required=True)
    args = parser.parse_args()
    years = [2025, 2026]
    run_stacks(args.directory, args.league, years)
    report(args.directory, args.league, years)
    long_replay(args.directory, args.league, range(2013, 2025))


if __name__ == "__main__":
    main()
