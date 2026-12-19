from types import SimpleNamespace

import pytest

from scripts.restore_nhl_finals import missing, archive


def test_backfill_skips_existing_and_rejects_changed_finals(tmp_path):
    row = dict(game_id=1, season_id="20152016", game_date="2015-10-10", home_team_id=10, away_team_id=8,
               home_goal_count=3, away_goal_count=2, provider_final=True, provider_pending_final=False)
    teams = {10: "Toronto", 8: "Montreal"}
    assert missing({1: row}, {}, teams)[0]["home_team"] == "Toronto"
    stored = SimpleNamespace(**row)
    assert not missing({1: row}, {1: stored}, teams)
    stored.home_goal_count = 4
    with pytest.raises(ValueError):
        missing({1: row}, {1: stored}, teams)
    (tmp_path / "checksums.sha256").write_text("invalid")
    with pytest.raises(ValueError):
        archive(tmp_path, {})
