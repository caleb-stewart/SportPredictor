"""Recursive league ratings using earlier dates, with a diagonal-only control."""

import numpy as np
import pandas as pd

CONTEXT = ["adjusted_goals", "adjusted_shots", "adjusted_wins"]
LOCAL = ["local_goals", "local_shots", "local_wins"]


class Ratings:
    """One covariance matrix for three parallel linear models in game-noise units."""

    def __init__(self, n):
        self.mean = np.zeros((n, 3))
        self.covariance = np.eye(n) / 12

    def offseason(self):
        self.mean *= 0.5
        self.covariance *= 0.25
        self.covariance += np.eye(len(self.mean)) / 16

    def predict(self, home, away):
        return self.mean[home] - self.mean[away]

    def update(self, h, a, observed, *, local=False):
        # H has one +1 and one -1 per game. Condition on the whole date in
        # one update so a result cannot change an earlier forecast that day.
        cross = self.covariance[:, h] - self.covariance[:, a]
        innovation = np.eye(len(h)) + cross[h] - cross[a]
        gain = np.linalg.solve(innovation, cross.T).T
        self.mean += gain @ (observed - self.predict(h, a))
        self.covariance -= gain @ cross.T
        self.covariance = (self.covariance + self.covariance.T) * 0.5
        if local:
            self.covariance = np.diag(np.diag(self.covariance))
        # One step of drift per appearance, only for teams playing today.
        self.covariance[h, h] += 0.0016
        self.covariance[a, a] += 0.0016


def adjusted(games, fixtures=None):
    pending = None
    if fixtures is not None:
        if (
            fixtures.empty
            or fixtures.game_date.nunique() != 1
            or games.game_date.max() >= fixtures.game_date.min()
            or not fixtures.year.eq(games.year.iloc[-1]).all()
        ):
            raise ValueError("Fixtures must follow the history within this season")
        pending = fixtures.game_date.min()
        schedule = fixtures[["game_id", "year", "game_date", "home_team_id", "away_team_id"]]
        games = pd.concat([games, schedule], ignore_index=True)
    if not games.game_date.is_monotonic_increasing or games.game_id.duplicated().any():
        raise ValueError("Expected ordered unique games")
    teams = pd.unique(pd.concat([games.home_team_id, games.away_team_id]))
    index = {team: i for i, team in enumerate(teams)}
    home = games.home_team_id.map(index).to_numpy()
    away = games.away_team_id.map(index).to_numpy()
    results = np.column_stack(
        [
            np.clip(games.home_goal_count - games.away_goal_count, -4, 4) - 0.25,
            np.clip(games.home_shots_on_goal_total - games.away_shots_on_goal_total, -22, 22) - 1.5,
            games.home_win - 0.54,
        ]
    )
    years = games.year.to_numpy()
    linked, local = Ratings(len(index)), Ratings(len(index))
    previous = None
    values = np.empty((len(games), 6))
    for day, ix in games.groupby("game_date", sort=False).indices.items():
        h, a = home[ix], away[ix]
        if np.unique(np.concatenate((h, a))).size != 2 * len(h):
            raise ValueError("Ambiguous same-day schedule")
        if previous is not None and years[ix[0]] != previous:
            linked.offseason()
            local.offseason()
        previous = years[ix[0]]
        values[ix, :3] = linked.predict(h, a)
        values[ix, 3:] = local.predict(h, a)
        if day == pending:
            continue
        linked.update(h, a, results[ix])
        local.update(h, a, results[ix], local=True)
    return pd.DataFrame(values, columns=[*CONTEXT, *LOCAL], index=games.game_id)
