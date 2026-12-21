import numpy as np
import pandas as pd
import pytest

from scripts.nhl_rink_events import PRIOR, design


def test_venue_only_enters_after_game_and_never_changes_control():
    frame = pd.DataFrame(dict(home_team_id=1, away_team_id=2, year=2026,
                              game_date=pd.date_range("2026-10-01",periods=14)))
    history = {i:(1.,np.stack([2*PRIOR,1.2*PRIOR])) for i in frame.index}
    venues = dict.fromkeys(frame.index,"A")
    first,ready = design(frame,venues,history)
    assert ready[5:].all() and not ready[:5].any()
    changed,_ = design(frame,{**venues,7:"B"},history)
    assert not np.allclose(changed["corrected"][8:],first["corrected"][8:])
    np.testing.assert_array_equal(changed["corrected"][:8],first["corrected"][:8])
    np.testing.assert_array_equal(changed["ordinary"],first["ordinary"])
    history[7] = (1.,np.zeros((2,len(PRIOR))))
    later,_ = design(frame,venues,history)
    np.testing.assert_array_equal(later["ordinary"][:8],first["ordinary"][:8])
    assert not np.allclose(later["ordinary"][8:],first["ordinary"][8:])
    with pytest.raises(ValueError):
        design(frame.assign(away_team_id=1),venues,history)
