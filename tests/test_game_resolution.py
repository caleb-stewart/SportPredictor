from services.game_resolution import is_game_final, resolution_state


def test_live_score_is_not_final():
    assert resolution_state(status="In Progress (2:00 remaining in 3rd)", home_score=3, away_score=1) == "live"
    assert not is_game_final(status="In Progress", home_score=3, away_score=1)


def test_end_of_game_waits_for_provider_final_flag():
    assert resolution_state(status="End of Game", home_score=4, away_score=1) == "awaiting_final"
    assert resolution_state(status="End of Game", provider_pending_final=True, home_score=4, away_score=1) == "awaiting_final"
    assert resolution_state(status="End of Game", provider_final=True, home_score=4, away_score=1) == "final"


def test_explicit_false_flag_overrides_misleading_final_text():
    assert resolution_state(status="Final", provider_final=False, home_score=4, away_score=1) == "awaiting_final"


def test_final_status_is_final_without_score_inference():
    assert resolution_state(status="Final SO", home_score=4, away_score=3) == "final"
    assert resolution_state(status="Final OT", period="4", home_score=2, away_score=3) == "final"
    assert is_game_final(status="Final", home_score=0, away_score=0)


def test_scheduled_and_live_provider_states_override_default_periods():
    assert resolution_state(status="7:05PM", period="1") == "scheduled"
    assert resolution_state(status="Live", provider_final=False) == "live"
    assert resolution_state(status="03:14 OT", period="4", home_score=2, away_score=2) == "live"
    assert resolution_state(status="End of Game", period="4") == "awaiting_final"
    assert resolution_state(period="4", provider_final=False, home_score=2, away_score=2) == "live"
