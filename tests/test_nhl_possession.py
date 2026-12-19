import numpy as np
import pandas as pd

from scripts.nhl_possession import audit, following, summarize


def test_same_second_ambiguity_and_stoppages_do_not_leak_across_periods():
    x = pd.DataFrame(dict(game_id=2026020001, seconds=[0, 10, 18, 18, 20, 29, 30, 31, 1199, 0],
                          event_type=["hit", "shot", "shot", "shot", "hit", "faceoff", "shot", "hit", "hit", "shot"],
                          period=[1]*9+[2], home=[1, 1, 1, 0, 0, 1, 0, 1, 0, 1]))
    np.testing.assert_array_equal(following(x, x.event_type.eq("shot")), [1, 0, 0, 0, 0, -1, 0, 0, 0, 0])


def test_reorder_clock_validate_goals_and_skip_coincident_minors():
    games = pd.DataFrame(dict(home_team="OTT", away_team="TOR", game_date=pd.Timestamp("2025-01-01"),
                              home_score=2, away_score=1, period_ending="SO", winning_team="OTT"), index=[1, 2])
    x = pd.DataFrame(dict(game_id=1, game_date="2025-01-01", period=1, event_id=range(6),
                          event_type=["goal", "faceoff", "penalty", "penalty", "penalty", "goal"],
                          owner_team=["OTT", "TOR", "TOR", "OTT", "OTT", "TOR"], zone_code=["O", "D"]*3,
                          time_in_period=[f"00:{s:02d}:00" for s in [10, 7, 20, 20, 40, 50]],
                          duration=[0, 0, 2, 2, 2, 0], desc_key="hooking", drawn_by_player_id=1))
    clean, skipped = audit(x, games)
    assert skipped == [2]
    assert clean.event_type.iloc[0] == "faceoff"
    counts = summarize(clean)
    assert counts["discipline_minor", 1].iloc[0] == 1
    assert counts["discipline_minor", 0].iloc[0] == 0
    assert counts["faceoff_lost", 0].iloc[0] == 1
    assert counts["faceoff_starts", 1].iloc[0] == 1
    assert audit(x.iloc[:-1], games)[1] == [1, 2]
