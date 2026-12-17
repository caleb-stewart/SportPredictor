import numpy as np
import pandas as pd

from services.goalie_rotation import COLUMNS, rotation_summary, samples


def test_earlier_day_features_are_independent_of_eventual_starter_and_saves():
    games = pd.DataFrame(
        [
            {
                "game_id": i,
                "year": 2025,
                "game_date": pd.Timestamp(2025, 10, i),
                "home_team_id": 1,
                "away_team_id": 2,
            }
            for i in (1, 2, 3)
        ]
    )
    records = {
        i: [{"playerId": p, "homeRoad": "H", "gamesStarted": 1, "shotsAgainst": 32, "saves": 30}]
        for i, p in [(1, 11), (2, 12), (3, 11)]
    }
    old = samples(games, records)
    records[3][0].update(playerId=99, saves=10)
    new = samples(games, records)
    pd.testing.assert_frame_equal(old[COLUMNS], new[COLUMNS])
    assert old[old.game_id == 3].label.sum() == 1
    assert new[new.game_id == 3].label.sum() == 0
    upcoming = samples(games.iloc[:2], records, games.iloc[2:])
    pd.testing.assert_frame_equal(upcoming[COLUMNS], new[new.game_id == 3][COLUMNS].reset_index(drop=True))
    result = rotation_summary(new, np.full(len(new), 0.5))
    assert result.loc[(3, "H"), "model_hit"] == 0
    assert result.loc[(3, "H"), "v4_pick"] == 11
    assert result.loc[(3, "H"), "expected"] == result.loc[(3, "H"), "actual"]


def test_same_day_appearance_cannot_update_second_team():
    games = pd.DataFrame(
        [
            {
                "game_id": i,
                "year": 2025,
                "game_date": pd.Timestamp(2025, 10, d),
                "home_team_id": home,
                "away_team_id": away,
            }
            for i, d, home, away in [(1, 1, 3, 4), (2, 2, 1, 2), (3, 2, 3, 4)]
        ]
    )
    records = {
        i: [{"playerId": 55, "homeRoad": "H", "gamesStarted": 1, "shotsAgainst": 25, "saves": 23}]
        for i in (1, 2)
    }
    frame = samples(games, records)
    assert frame[frame.game_id == 3].experience.tolist() == [25]
