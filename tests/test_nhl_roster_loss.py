import numpy as np
import pandas as pd

from scripts.nhl_roster_loss import design, regulars


def test_appearance_projection_never_uses_current_lineup():
    games = pd.DataFrame(dict(game_date=pd.date_range("2025-04-01", periods=15), year=2024,
                              home_team_id=1, away_team_id=2))
    roster = [[{8000001, 8000002} for _ in games.index], [{8000003} for _ in games.index]]
    valid = np.ones(len(games), bool)
    reports = pd.DataFrame(dict(player=[8000001], available=[pd.Timestamp("2025-04-01")],
                                signed=[pd.Timestamp("2025-01-01")], value=[8.]))
    first, ready = design(games, roster, valid, reports)
    assert ready.tolist() == [False]*12+[True]*3
    roster[0][12] = {8000002}
    after, _ = design(games, roster, valid, reports)
    np.testing.assert_array_equal(first[:13], after[:13])
    assert after[13, 3] < 0 and after[14, 3] > 0
    assert list(regulars([{1}]*5+[{2}]*7)) == [(2, 7/12, 1, 1.)]
