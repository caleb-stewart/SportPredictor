"""Two-way, full-game pregame observations. Independent of results and live app."""
import datetime as dt
import math

PARTNERS = {"US": "DraftKings", "CAN": "FanDuel"}
MARKET = "MONEY_LINE_2_WAY"


def quote(home, away, updated, start):
    if updated.tzinfo is None or start.tzinfo is None:
        return None
    if not dt.timedelta(minutes=10) <= start - updated <= dt.timedelta(hours=6):
        return None
    if not all(type(x) in (float, int) and math.isfinite(x) and abs(x) >= 100 for x in (home, away)):
        return None
    h, a = [100 / (100 + x) if x > 0 else -x / (100 - x) for x in (home, away)]
    return h / (h + a) if 1 <= h + a <= 1.12 else None


def combine(base, markets, weight):
    if not 0 < base < 1 or not 0 <= weight <= 1 or not all(0 < p < 1 for p in markets):
        raise ValueError("Invalid probability or market weight")
    if not markets:
        return base
    return (1 - weight) * base + weight * sum(markets) / len(markets)
