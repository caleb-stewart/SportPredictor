"""Clock and workload measurements shared by research and the live trial."""
import math
from zoneinfo import ZoneInfo

ZONE_NAMES = {
    "New_York": (*range(1, 16), 17, 29),
    "Chicago": (16, 18, 19, 25, 30, 52),
    "Denver": (20, 21, 22, 59, 68),
    "Los_Angeles": (24, 26, 28, 54, 55),
    "Vancouver": (23,),
    "Phoenix": (27, 53),
}
CLUB = {i: z for z, teams in ZONE_NAMES.items() for i in teams}


ZONES = {k: ZoneInfo("America/" + name) for k, name in CLUB.items()}


def offset(team, now):
    return now.astimezone(ZONES[team]).utcoffset().total_seconds() / 3600


def clock(utc_hour, shift):
    # Hours after local midnight up to 04:00 count as late evening.
    hour = (utc_hour + shift - 4) % 24 + 4
    return [max(0, 17-hour), max(0, hour-20), hour-19]


def effects(team, rink, now, previous):
    last, site, _ = previous[-1]
    gaps = [(now-date).total_seconds()/3600 for date, _, _ in previous]
    gap = gaps[-1]
    if min(gaps) <= 0:
        raise ValueError("Nonpositive time gap")
    recovery = ([max(0, h-gap) for h in (24, 36, 54, 84)] + [gap < 26, gap > 120])
    workload = ([sum(d <= h for d in gaps) for h in (72, 120, 168)] + [
        sum(math.exp(-d/48) for d in gaps),
        sum(math.exp(-d/48)*extra for d, (_, _, extra) in zip(gaps, previous, strict=True)),
        int(gap < 36 and previous[-1][2])])
    origin = offset(team, now)
    destination = offset(rink, now)
    hours = now.hour + now.minute/60
    old = offset(site, last) if gap <= 120 else origin
    difference = old - destination
    residual = math.copysign(max(0, abs(difference)-max(0, gap/24-1)), difference)
    acclimated = destination + residual
    fatigue = clock(hours, acclimated) + [abs(residual), abs(difference)*(gap < 36)]
    return recovery, workload, clock(hours, origin), fatigue
