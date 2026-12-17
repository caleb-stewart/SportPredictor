import json

from scripts.player_backfill import save, select


def test_bounded_recent_first_resume_and_cooldown(tmp_path):
    rows = [{"game_id": gid, "league_id": 1} for gid in range(1, 41)] + [{"game_id": 999, "league_id": 4}]
    save(tmp_path / "players/whl/40.json", {"game_id": 40})
    save(tmp_path / "history/whl/39.json", {"game_id": 39})
    save(tmp_path / "history/whl/39.json", {"game_id": 0})
    assert json.loads((tmp_path / "history/whl/39.json").read_text()) == {"game_id": 39}
    queue, counts = select(rows, tmp_path, {"nhl": 101, "box-whl-38": 101}, 100, {"37": 3})
    assert counts == {"nhl": 1, "whl": 38}
    assert [r["game_id"] for r in reversed(queue)] == list(range(36, 18, -1))
    queue, _ = select(rows, tmp_path, {"nhl": 101}, 102, {"whl": "access denied"})
    assert [r["game_id"] for r in queue] == [999]
