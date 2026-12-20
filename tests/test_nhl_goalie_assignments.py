import pandas as pd

from scripts.nhl_goalie_assignments import context, first_reports


def test_relief_usage_excludes_starts_and_preserves_days():
    day = pd.Timestamp("2026-12-15")
    first, last = day-pd.Timedelta(days=4), day-pd.Timedelta(days=1)
    past = [([], [(23, 1., .4)], first), ([], [(24, .2, -2.), (23, 1., .7)], last)]
    values = context(past, 23, day, 3, {(3, last, 23): 20, (3, first, 23): 40}, .6, .5, .01)
    assert values[3] and not values[4] and values[5]
    assert values[8] == .5 and values[10] == .5
    assert not context(past, 0, day, 3, {}, .5, .5, 0)[3]


def test_first_pregame_goalie_report_requires_two_confirmations():
    games = pd.DataFrame(dict(home_team_id=[1], away_team_id=[2], time_start=["2026-12-15T02:00:00Z"]),
                         index=[11])

    def report(minute, home, away):
        def goalie(pid):
            return [dict(player=pid, position="G", scratch=False, starter=bool(pid))]
        return dict(league="nhl", home_team_id=1, away_team_id=2, game_id=11,
                    scheduled="2026-12-15T02:00:00Z", observed=f"2026-12-15T01:{minute}:00Z",
                    roster=dict(home=goalie(home), away=goalie(away)))

    rows = [report(51, 8, 9), report(10, 2, 2), report(30, 0, 9), dict(report(20, 3, 4), away_team_id=7)]
    assert first_reports(games, rows) == {}
    rows.extend([report(50, 10, 11), report(45, 12, 13)])
    assert first_reports(games, rows)[11][1:] == (12, 13)
