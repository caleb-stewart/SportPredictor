import numpy as np
import pandas as pd

from scripts.nhl_availability_reports import accept, observations, shifts


def test_availability_strict_deadlines_and_identity():
    g = pd.Series(dict(home_team_id=1, away_team_id=2, year=2026,
                       game_date=pd.Timestamp("2026-10-21"), time_start="2026-10-22T01:00:00Z"))
    data = pd.DataFrame(dict(team_id=[1]*20+[2]*20, game_date="2026-10-21", season=20262027,
                             capture_type="live", reported_category="projected", eligible_pregame=True,
                             review_required=False, captured_at="2026-10-21T18:50:00-06:00",
                             player_id=np.arange(8000100, 8000140), player_id_resolved=True))
    assert accept(g, data)[1][8000100] == 1
    for key, value in [("team_id", 3), ("capture_type", "historical"), ("player_id", 8000101),
                       ("captured_at", "2026-10-22T00:50:01Z"), ("captured_at", "2026-10-22T00:50:00"),
                       ("eligible_pregame", False), ("review_required", True)]:
        changed = data.copy()
        changed.loc[0, key] = value
        assert isinstance(accept(g, changed), str)
    assert accept(g, data.iloc[4:]) == "incomplete"


def test_regulars_ignore_target_rosters_and_future_contract_reports():
    dates = pd.date_range("2026-10-01", periods=13)
    frame = pd.DataFrame(dict(year=2026, game_date=dates, home_team_id=1, away_team_id=2))
    reports = {12: {1: {101: 0}, 2: {202: 1}}}
    rosters = [[{101}]*13, [{202}]*13]
    obs, ready = observations(frame, reports, rosters, [True]*13)
    rosters[0][-1] = {303}
    revised, _ = observations(frame, reports, rosters, [True]*13)
    pd.testing.assert_frame_equal(obs, revised)
    assert ready.sum() == 1
    claims = pd.DataFrame(dict(player=[101], available=[dates[-1]+pd.Timedelta(days=1)],
                               signed=[dates[0]], value=[10.]))
    shift = shifts(13, obs, ready, claims)
    assert shift["value"][-1] == -.03 and shift["stars"][-1] == 0
