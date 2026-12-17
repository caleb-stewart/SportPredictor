import pytest

from scripts.development_source import checked, digest, normalize


def test_minimal_season_record_discards_identifying_fields():
    p = normalize(
        {
            "sql_birthdate": "2007-12-31",
            "games_played": "11",
            "player_id": "33",
            "goals": "1",
            "assists": "2",
            "last_name": "Test",
        },
        "whl",
        2024,
    )
    assert p == {"id": 33, "born": 2007, "gp": 11, "goals": 1, "assists": 2}
    n = normalize(
        {"playerId": 3, "gamesPlayed": 10, "birthDate": None, "goals": 1, "assists": 0}, "bios", 2024
    )
    assert n["born"] is None
    with pytest.raises(ValueError):
        normalize({"playerId": 2, "gamesPlayed": 10, "blockedShots": 1, "takeaways": -1}, "realtime", 2025)


def test_page_rejects_mismatched_or_duplicate_sources():
    page = {"kind": "bios", "year": 2024, "start": 0, "rows": [{"id": 1}, {"id": 2}], "total": 950}
    original = digest(page)
    checked(page, "bios", 2024, 0)
    with pytest.raises(ValueError):
        checked(page, "bios", 2025, 0)
    page["rows"][1]["id"] = 1
    assert digest(page) != original
    with pytest.raises(ValueError):
        checked(page, "bios", 2024, 0)
