import datetime as dt

import pytest

from scripts.nhl_opportunity_review import EXPECTED, RULE, grade


def fixture(i):
    date = dt.date(2026,12,21)+dt.timedelta(days=i//10)
    game = dict(game_id=2026020585+i, league_id=4, game_date=date.isoformat(), home_team_id=1,
                away_team_id=2, scheduled_time_utc=f"{date}T19:00:00Z", home_goal_count=3,
                away_goal_count=2, provider_final=True, provider_pending_final=False, verified_stats=True)
    pick = dict(game, issued=f"{date}T18:30:00Z", trial=RULE.name, weights=RULE.weights, route="split",
                baseline=.45, nine=.45, twelve=.45, opportunity=.55)
    return game, pick


def test_missing_displaced_and_fallback_receipts():
    rows, picks = zip(*(fixture(i) for i in range(5)))
    picks[1].update(route="fallback_base", opportunity=.45)
    picks[2].update(issued=picks[2]["scheduled_time_utc"])
    rows[3].update(verified_stats=False)
    out = grade(rows, {p["game_id"]:p for p in picks[:4]})
    assert out["finals"] == 4 and out["accuracy"]["opportunity"] == .25
    assert out["missing"] == [rows[i]["game_id"] for i in (2,4)]
    assert out["pending"] == [rows[3]["game_id"]]
    assert out["fallback"] == [rows[1]["game_id"]]
    assert out["full"] == dict(games=1, correct=1, fixed=1, lost=0)
    assert not out["meets_review_criteria"] and out["weekly_95"] is None
    assert out["wins_still_needed"] == 471
    with pytest.raises(ValueError):
        grade([rows[0], rows[0]], {})


def test_no_early_success_or_fallback_only_success():
    rows, items = zip(*(fixture(i) for i in range(len(EXPECTED))))
    picks = {p["game_id"]:p for p in items}
    assert not grade(rows[:-1], picks)["meets_review_criteria"]
    assert grade(rows, picks)["meets_review_criteria"]
    for p in items:
        p.update(route="fallback_nine", nine=.55)
    assert not grade(rows, picks)["meets_review_criteria"]
    for i, p in enumerate(items):
        p.update(route="split", opportunity=.55 if i%100 < 62 else .45)
    borderline = grade(rows, picks)
    assert borderline["complete"] and borderline["accuracy"]["opportunity"] >= .62
    assert borderline["wilson_low"] < .62 and not borderline["meets_review_criteria"]


def test_unfinished_games_separate_from_graded_and_moved_receipts():
    rows, picks = zip(*(fixture(i) for i in range(5)))
    for r in rows[1:]:
        r.update(provider_final=False, verified_stats=False)
    rows[2].update(scheduled_time_utc="2026-12-21T20:00:00Z")
    rows[3].update(scheduled_time_utc=None)
    out = grade(rows[:4], {p["game_id"]:p for p in picks})
    assert out["evidence"] == dict(backed_up=5, graded=1, awaiting_final=[rows[1]["game_id"]],
                                   misaligned=[rows[2]["game_id"], rows[3]["game_id"]])
    assert out["orphaned_picks"] == [rows[4]["game_id"]]
    assert out["accuracy"]["opportunity"] == 1 and out["finals"] == 1
    assert out["verified_receipts"] == 1 and not out["missing"]
    assert out["targets"]["point"]["required"] == 472
    assert out["targets"]["wilson"]["required"] == 498
    assert out["targets"]["wilson"]["fraction_of_remaining"] == 497/759
    assert not out["meets_review_criteria"]


def test_point_possible_while_wilson_out_of_reach():
    from scripts.nhl_opportunity_review import progress, wilson_lower

    assert wilson_lower(497, 760) < .62 <= wilson_lower(498, 760)
    targets = progress(470, 755)
    assert targets["point"]["possible"] and not targets["wilson"]["possible"]
    assert targets["point"]["fraction_of_remaining"] == .4
    assert progress(498, 760)["wilson"]["fraction_of_remaining"] is None
