import numpy as np
import pandas as pd
import pytest

from scripts.nhl_team_depth import design, measures


def test_breadth_and_sample_adjustment():
    teams = np.zeros((2, 18, 4))
    teams[:, :, 2] = 900
    teams[0, :, 0] = 1
    teams[1, -1, 0] = 18
    teams[1, 0, 1] = 1
    result = measures(teams)
    np.testing.assert_allclose(result[0], [1, 0, 1, 18, 0, 1/18, 0, .5, .5, 0])
    np.testing.assert_allclose(result[1], [1/18, 1/18, 1, 18, 1, 1/18-1, 0, .5, 0, 0])


def test_previous_valid_boxes_only_with_venue_changes_and_new_season():
    games = pd.DataFrame(dict(year=[2025]*4+[2026], game_date=pd.date_range("2026-01-01", periods=5),
                              home_team_id=[1, 2, 1, 1, 1], away_team_id=[2, 1, 2, 2, 2]))
    boxes = np.zeros((5, 2, 10))
    boxes[0, 0] = 4
    boxes[1, 1] = 2
    boxes[2, 0] = np.nan
    boxes[3, 0] = 100
    inputs, ready = design(games, boxes, 2)
    assert ready.tolist() == [False, False, True, True, False]
    np.testing.assert_allclose(inputs["all"][2:4], 3)
    np.testing.assert_allclose(inputs["fatigue"][2:4], 3)
    games.loc[1, "game_date"] = games.game_date.iloc[0]
    with pytest.raises(ValueError):
        design(games, boxes, 2)
