import hashlib
import json

import numpy as np
import pytest

from scripts.shot_consistency import audit, disputed, shots
from services.hockey_v4 import features
from tests.test_offseason import sample_box, schedule


def test_missing_shots_apply_to_the_shooting_team():
    g = next(schedule().itertuples())
    box = sample_box()
    assert disputed(g, box, "whl") == ("valid", None)
    box["home"]["goalies"][0]["shots"] = 26
    assert disputed(g, box, "whl") == ("shots", (0, 2))
    box["away"]["goalies"][0]["shots"] = 36
    assert disputed(g, box, "whl") == ("shots", (5, 2))
    box["away"]["id"] = 1
    assert disputed(g, box, "whl") == ("lineup", None)


@pytest.mark.parametrize("league", ["whl", "nhl"])
def test_both_paths_preserve_unaffected_history_and_the_disputed_game(league):
    games = schedule()
    games["away_power_play_percentage"] = games["home_power_play_percentage"] = 0.1
    games["away_faceoff_win_percentage"] = games["home_faceoff_win_percentage"] = 0.5
    original = features(games, league)[["shots", "recent_shots"]]
    paths = shots(games, {7: (2, 0)}, league)
    np.testing.assert_allclose(paths[:, 0, :], original)
    for i in (1, 2):
        np.testing.assert_allclose(paths[:8, i, :], original.iloc[:8])
    assert (paths[8, 1, :] > paths[8, 0, :]).all()
    assert (paths[8, 2, :] < paths[8, 0, :]).all()


def test_source_is_pinned(tmp_path):
    path = tmp_path / "players/whl/0.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(sample_box()))
    hashes = {"0": hashlib.sha256(path.read_bytes()).hexdigest()}
    games = schedule().iloc[:1]
    assert not audit(games, tmp_path, "whl", hashes)[0]
    path.write_text("{}")
    with pytest.raises(ValueError, match="Changed"):
        audit(games, tmp_path, "whl", hashes)
