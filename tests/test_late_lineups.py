import datetime as dt
import json

from scripts.late_lineups import reserve
from scripts.v4_daily import run
from scripts.v4_feed import late_rows


def test_single_attempt_with_missing_comparison_and_provider_backoff(tmp_path):
    daily, dest = tmp_path / "daily", tmp_path / "shadow"
    dest.mkdir()
    (daily / "comparisons").mkdir(parents=True)
    now = dt.datetime.now(dt.UTC)
    for i, left in enumerate([120, 120, 120, 120, 0, 151, 89]):
        (dest / f"nhl-{i}.json").write_text(
            json.dumps(
                {
                    "league": "nhl",
                    "game_id": i,
                    "issued": now.isoformat(),
                    "scheduled": (now + dt.timedelta(seconds=left)).isoformat(),
                }
            )
        )
    (daily / "comparisons/nhl-1.json").write_text("{}")
    recent = daily / "lineups/nhl-2"
    recent.mkdir(parents=True)
    (recent / "obs.json").write_text(json.dumps({"observed": now.isoformat()}))
    wait = daily / "cooldowns.json"
    wait.write_text(json.dumps({"nhl": now.timestamp() + 1}))
    assert not list(reserve(daily, dest, now))
    wait.write_text("{}")
    assert list(reserve(daily, dest, now)) == ["nhl-0", "nhl-3"]
    assert not list(reserve(daily, dest, now))


def test_late_export_rechecks_schedule_and_league():
    now = dt.datetime.now(dt.UTC)
    row = {"league_id": 4, "game_id": 2, "scheduled_time_utc": now + dt.timedelta(seconds=100)}
    rows = [row, dict(row, league_id=1), dict(row, game_id=3), dict(row, scheduled_time_utc=now)]
    assert late_rows(rows, {"nhl-2"}, now) == [row]


def test_late_failure_persists_cooldown_and_does_not_replace_latest(tmp_path):
    now = dt.datetime.now(dt.UTC)
    daily = tmp_path / "daily/20261214"
    daily.mkdir(parents=True)
    (daily / "latest.json").write_text("{}")
    payload = {
        "asof": now.isoformat(),
        "games": [{}],
        "late": ["nhl-1"],
        "observations": [],
        "cooldowns": {"nhl": 123},
        "lineup_errors": [["nhl", 1, 429]],
    }
    report = run(tmp_path, dt.date(2026, 12, 14), payload, now)
    assert report["issued"] == []
    assert json.loads((daily / "cooldowns.json").read_text()) == {"nhl": 123}
    assert (daily / "latest.json").read_text() == "{}"
    assert len(list((daily / "late-reports").glob("*.gz"))) == 1
