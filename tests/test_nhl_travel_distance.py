import numpy as np
import pandas as pd
import pytest

from scripts.nhl_travel_distance import design, leg


def test_route_sign_rest_and_new_season():
    places = {1:(0.,0.),2:(0.,10.)}
    km, east, north = leg(places[1],places[2])
    assert km == pytest.approx(1111.95,abs=.01) and east == pytest.approx(km) and north == 0.
    games = pd.DataFrame(dict(year=[2025]*3+[2026],game_date=pd.to_datetime(
        ["2025-11-01","2025-11-02","2025-11-06","2026-11-01"]),
        home_team_id=1,away_team_id=2,home_win=1))
    x, ready = design(games, places)
    assert ready.tolist() == [False,True,True,False]
    assert x["trip"][1,0] == -2 and x["trip"][3,0] == -1
    assert x["load"][2,1] == pytest.approx(-3*km)
    assert x["load"][2,0] == pytest.approx(-km)
    np.testing.assert_array_equal(x["joint"], design(games.assign(home_win=0), places)[0]["joint"])
    games.loc[1,"game_date"] = games.loc[0,"game_date"]
    with pytest.raises(ValueError):
        design(games, places)
