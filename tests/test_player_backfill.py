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


def test_earlier_queue_is_separate_and_respects_provider_pause(tmp_path):
    rows = [{"game_id": 1, "league_id": 1}, {"game_id": 2, "league_id": 1}, {"game_id": 3, "league_id": 4}]
    save(tmp_path / "earlier/whl/1.json", {})
    queue, counts = select(rows, tmp_path, {"nhl": 110}, 100, folder_name="earlier")
    assert counts == {"whl": 1, "nhl": 1}
    assert [g["game_id"] for g in queue] == [2]
    assert select(rows, tmp_path, {}, 100)[1] == {"whl": 2, "nhl": 1}


def test_earlier_completion_does_not_change_original_study(monkeypatch, tmp_path):
    from scripts import player_backfill as worker

    daily = tmp_path / "daily/20261214"
    main = {"remaining": {"nhl": 1, "whl": 0}}
    save(daily / "history/latest.json", main)
    monkeypatch.setattr(worker, "baseline", lambda *args: [])
    monkeypatch.setattr(worker.time, "time", lambda: 27)
    monkeypatch.setattr(worker.os, "umask", lambda _: None)
    worker.run(tmp_path, earlier=True)
    assert json.loads((daily / "history/latest.json").read_bytes()) == main
    assert not (daily / "history/complete.json").exists()
    assert (daily / "earlier/complete.json").exists()
