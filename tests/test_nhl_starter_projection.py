import numpy as np
import pandas as pd

from scripts.nhl_starter_projection import Choices, project


def test_candidate_construction_tracks_rotation_and_unknown():
    choices = Choices(1)
    previous = [(None, [(p,)], pd.Timestamp("2025-01-01") + pd.Timedelta(i, "D"))
                for i, p in enumerate([12, 11, 12, 11, 11])]
    choices.record(0, 0, previous, pd.Timestamp("2025-01-06"), {11: .15, 12: .01})
    assert choices.ids[0, :4].tolist() == [11, 12, 0, -1]
    np.testing.assert_allclose(choices.frequency[0, :3], [.15, .4, 0])
    assert choices.x[0, 0, 4] == .4
    assert choices.skill[0, 2] == 0


def test_target_starters_cannot_change_own_projections_or_earlier_fit():
    years = np.repeat([2019, 2020, 2021], [600, 600, 20])
    choices = Choices(len(years)//2)
    choices.ids[:, :3] = [3, 4, 0]
    choices.x[:, :3, 0] = [1, 0, 0]
    choices.x[:, :3, 1] = [0, 1, 0]
    choices.skill[::2, :3] = [.25, -.1, 0]
    choices.frequency[:, :3] = [.3, .7, 0]
    labels = np.resize([3, 3, 3, 4, 5], len(years))
    values, ready, audit = project(choices, years, labels)
    assert not ready[:300].any() and ready[300:].all()
    assert audit[2021] == dict(starts=20, learned=12, rule=4, new=4)
    assert np.all(values[300:, 0] > 0)
    assert np.all(values[300:, 1] == .25)
    labels[-20:] = 4
    updated, _, audit = project(choices, years, labels)
    np.testing.assert_array_equal(values, updated)
    assert audit[2021]["learned"] == 0


def test_starter_audit_counts_absences_and_ambiguous_starts():
    from scripts.nhl_starter_audit import score

    index = pd.MultiIndex.from_product([[1, 2], ["H", "R"]])
    data = pd.DataFrame(dict(year=2026, learned=[10, -1, 0, 3], model_pick=[11, 20, 30, 3],
                             v4_pick=[10, 20, 31, 3], proxy=[10, 0, 31, 3]), index=index)
    rows = {1: [dict(gameId=1, homeRoad="H", gamesStarted=1, playerId=10),
                dict(gameId=1, homeRoad="R", gamesStarted=1, playerId=20)],
            2: [dict(gameId=2, homeRoad="H", gamesStarted=1, playerId=30),
                dict(gameId=2, homeRoad="R", gamesStarted=1, playerId=3),
                dict(gameId=2, homeRoad="R", gamesStarted=1, playerId=4)]}
    audit = score(data, rows)["recent"]
    assert (audit["scheduled"], audit["official"], audit["paired"]) == (4, 3, 2)
    assert (audit["verifiable_proxy"], audit["proxy_errors"]) == (2, 1)
    assert audit["paired_hits"] == {"learned": 1, "model_pick": 1, "v4_pick": 1}
    assert audit["all_official_hits"]["model_pick"] == 2


def test_save_rate_shift_uses_only_matching_sides_and_handles_unknowns():
    from scripts.nhl_projected_saves import changes

    choices = Choices(2)
    choices.ids[:, :2] = [[1, 2], [3, 0], [4, 5], [6, 7]]
    choices.probabilities[:, :2] = [[.3, .7], [.6, .4], [.2, .8], [.6, .4]]
    rates = pd.DataFrame(dict(game_id=[10, 10, 10, 10], side=["H", "H", "R", "R"], pid=[1, 2, 3, 4],
                              quality=[.02, .04, .01, .05], base_rate=[.01, .01, .02, .02]))
    result = changes(pd.Index([10, 11]), choices, rates)
    np.testing.assert_allclose(result, [[.030, .04], [0, 0]])
