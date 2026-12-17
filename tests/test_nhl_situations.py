import numpy as np
import pandas as pd
import pytest

from services.nhl_situations import FIELDS, POWER, context, observations
from tests.test_offseason import schedule


def sample():
    rows = []
    for team, rival, place in (("A", "B", "HOME"), ("B", "A", "AWAY")):
        for sit in ("all", "5on5", "5on4", "4on5"):
            rows.append(
                dict(
                    gameId=0,
                    team=team,
                    opposingTeam=rival,
                    home_or_away=place,
                    situation=sit,
                    iceTime=2800 if sit == "5on5" else 300,
                    gameDate=20250301,
                    **dict.fromkeys(FIELDS, 1.0),
                )
            )
    return pd.DataFrame(rows)


def test_opposite_manpower_and_time_validation():
    df = sample()
    df.loc[2, "xGoalsFor"] = 2.0
    with pytest.raises(AssertionError):
        observations(df, schedule(), {0})
    df.loc[7, "xGoalsAgainst"] = 2.0
    result = observations(df, schedule(), {0})
    assert result[0][0, 4] == 2 and result[0][1, 6] == 2
    df.loc[[1, 5], "iceTime"] = 0
    assert not observations(df, schedule(), {0})
    with pytest.raises(ValueError, match="Duplicate"):
        observations(pd.concat([df, df]), schedule(), {0})


def test_disjoint_schedule_and_stale_games():
    frame = schedule()
    raw = observations(sample(), frame, {0})
    raw[0][0, 4] = 4
    x = context(frame, raw)
    np.testing.assert_array_equal(x.iloc[0], 0)
    assert x.loc[1, "power_attack"] > 0
    np.testing.assert_allclose(x.loc[1, POWER], x.loc[2, POWER])
    frame.loc[1, "game_date"] = frame.loc[0, "game_date"]
    with pytest.raises(ValueError, match="Ambiguous"):
        context(frame, raw)


def test_trip_direction():
    frame = schedule().iloc[:2].copy()
    frame.loc[0, "home_team_id"] = 26
    frame.loc[1, "away_team_id"] = 26
    result = context(frame, {})
    assert result.loc[1, "eastward"] == -3
    assert result.loc[1, "body_clock"] == -3
