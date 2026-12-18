"""Provider-aware game resolution state.

Scores are available while a hockey game is in progress, so a score is not
evidence that the result is final. This module is shared by ingestion,
settlement, API shaping, and tests.
"""

from __future__ import annotations

from typing import Any


FINAL_STATUS_TOKENS = {"4", "5", "6", "final", "final/ot", "final/so", "completed", "game over"}
AWAITING_FINAL_STATUS_TOKENS = {"end", "end of game", "awaiting final", "pending final"}


def coerce_provider_flag(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    token = str(value).strip().lower()
    if token in {"1", "true", "yes", "y", "on"}:
        return True
    if token in {"0", "false", "no", "n", "off"}:
        return False
    return None


def _status_token(value: Any) -> str:
    return str(value or "").strip().lower()


def is_final_status(value: Any) -> bool:
    token = _status_token(value)
    return token in FINAL_STATUS_TOKENS or token.startswith("final") or "completed" in token


def is_awaiting_final_status(value: Any) -> bool:
    token = _status_token(value)
    return token in AWAITING_FINAL_STATUS_TOKENS or "end of game" in token or "pending final" in token


def resolution_state(
    *,
    status: Any = None,
    period: Any = None,
    provider_final: Any = None,
    provider_pending_final: Any = None,
    home_score: Any = None,
    away_score: Any = None,
) -> str:
    """Return scheduled, live, awaiting_final, final, or unknown."""

    final_flag = coerce_provider_flag(provider_final)
    pending_flag = coerce_provider_flag(provider_pending_final)
    if pending_flag is True:
        return "awaiting_final"
    if final_flag is True:
        return "final"
    if final_flag is False and is_final_status(status):
        return "awaiting_final"
    if is_awaiting_final_status(status):
        return "awaiting_final"

    status_token = _status_token(status)
    period_token = _status_token(period)
    if status_token == "live" or "in progress" in status_token or (":" in status_token and " ot" in status_token):
        return "live"
    if final_flag is not False and (is_final_status(status) or is_final_status(period)):
        return "final"
    if (
        status_token in {"scheduled", "not started", "pre-game", "pregame"}
        or status_token.endswith(("am", "pm"))
        or period_token in {"", "0"}
    ) and home_score is None and away_score is None:
        return "scheduled"
    if (
        status_token in {"1", "2", "3"}
        or period_token in {"1", "2", "3"}
        or "in progress" in status_token
        or "remaining" in status_token
        or home_score is not None
        or away_score is not None
    ):
        return "live"
    if not status_token and not period_token:
        return "scheduled"
    return "unknown"


def is_game_final(**kwargs: Any) -> bool:
    return resolution_state(**kwargs) == "final"
