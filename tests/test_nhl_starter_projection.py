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
