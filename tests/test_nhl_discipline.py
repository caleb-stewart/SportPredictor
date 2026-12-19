import pytest

from services.nhl_discipline import features, new, offseason, summarize, update


def test_regulation_noncoincident_penalties():
    game = dict(home_code="CAR", away_code="MTL", penalties=[
        dict(periodDescriptor=dict(number=i, periodType="REG" if i < 4 else "OT"), penalties=[])
        for i in range(1, 5)])
    h = dict(duration=2, teamAbbrev={"default": "CAR"}, timeInPeriod="05:00", descKey="holding",
             drawnBy={"firstName": "test"})
    a = dict(h, teamAbbrev={"default": "MTL"}, descKey="elbowing")
    game["penalties"][0]["penalties"] = [h, a, dict(h, duration=4)]
    game["penalties"][1]["penalties"] = [h]
    game["penalties"][3]["penalties"] = [a]
    assert summarize(game) == [[1, 1, 1], [0, 0, 0]]
    del game["penalties"][2]
    with pytest.raises(ValueError):
        summarize(game)


def test_earlier_penalty_histories_change_sides():
    home, away = new(), new()
    for _ in range(10):
        update(home, [1, 0, 1], [2, 1, 1])
        update(away, [2, 1, 1], [1, 0, 1])
    offseason(home)
    offseason(away)
    assert features(home, away) == pytest.approx([-1, -1, 0, 1, 1, 0] * 2)
