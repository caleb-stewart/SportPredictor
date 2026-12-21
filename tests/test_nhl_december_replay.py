import json

import pytest

from scripts.nhl_december_replay import compare_saved, verify_cache


def test_retroactive_forecast_does_not_replace_fallback_or_missing_pick(tmp_path):
    row = dict(likelihood=.51, nine=.49, reference=.53, half=.5)
    assert compare_saved(tmp_path, 1, row) == 0
    folder = tmp_path/"nhl-expanded-trial"
    folder.mkdir()
    path = folder/"pick-1.json"
    pick = dict(baseline=.51, reference=.51, half=.51, route="fallback_base")
    path.write_text(json.dumps(pick))
    assert compare_saved(tmp_path, 1, row) == 0
    assert json.loads(path.read_bytes()) == pick
    path.write_text(json.dumps(dict(pick, route="split")))
    with pytest.raises(AssertionError):
        compare_saved(tmp_path, 1, row)
    path.write_text(json.dumps(dict(pick, route="split", reference=.53, half=.5)))
    assert compare_saved(tmp_path, 1, row) == 2


def test_partial_cache_rejected(tmp_path):
    (tmp_path/"extras.csv").write_text("stub")
    with pytest.raises(ValueError, match="inputs changed"):
        verify_cache(tmp_path)
