"""Shared contract between the host checker and the API. Standard library only."""

import datetime as dt
import json
import tempfile
from pathlib import Path

DEFAULT_STORE = Path("reports/.league-data-v1")
LIMIT = 2 * 1024 * 1024


def ttl(path):
    return 900 if any(s in path for s in ("next-slate", "upcoming", "/games/")) else 21600


def _reads():
    yield ("/leagues", b""), lambda d: {"whl", "nhl"} <= {row["code"] for row in d}
    for code in ("whl", "nhl"):
        prefix = "/leagues/" + code

        def scores(d, league=code):
            return d["games"] and all(g["league_code"] == league and g["is_final"] for g in d["games"])

        def slate(d, league=code, finals=scores):
            if d["games"]:
                return all(g["league_code"] == league for g in d["games"])
            return d.get("recent_results") and finals(d["recent_results"])

        yield (prefix + "/predictions/next-slate", b""), slate
        for days in (1, 3):
            yield (prefix + "/predictions/results/by-day", f"page=1&days_per_page={days}".encode()), (
                lambda d, finals=scores: d["items"] and all(finals(day) for day in d["items"])
            )
        yield (prefix + "/predictions/replays", b""), lambda d: isinstance(d, list) and d
        yield (prefix + "/teams", b"active_only=true"), lambda d: isinstance(d, list) and d
        yield (prefix + "/teams/performance", b"active_only=true"), lambda d, c=code: d["league_code"] == c and d["items"]
        # Unpublished models can legitimately have no daily reports.
        yield (prefix + "/reports/daily", b"limit=365"), lambda d: isinstance(d, list)


READS = dict(_reads())


def request_uri(key):
    path, query = key
    return path + ("?" + query.decode("ascii") if query else "")


def valid(key, body):
    try:
        return len(body) <= LIMIT and bool(READS[key](json.loads(body)))
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return False


def _file(directory, key):
    # Only exact allowlisted requests have slots. Check the URI again on read
    # so a change to the order can never return another league's response.
    return directory / f"read-{list(READS).index(key):02d}.snapshot"


def _fresh(key, timestamp):
    age = dt.datetime.now(dt.UTC) - dt.datetime.fromisoformat(timestamp)
    return 0 <= age.total_seconds() < ttl(key[0])


def save(directory, key, timestamp, body):
    if not valid(key, body) or not _fresh(key, timestamp):
        raise ValueError("Missing, invalid or expired league response")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = _file(directory, key)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(json.dumps([request_uri(key), timestamp]).encode() + b"\n" + body)
            stream.close()
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)


def load(directory, key):
    if key not in READS:
        return None
    try:
        with _file(directory, key).open("rb") as stream:
            uri, timestamp = json.loads(stream.readline(1024))
            if uri == request_uri(key) and _fresh(key, timestamp):
                body = stream.read(LIMIT + 1)
                if valid(key, body):
                    return timestamp, body
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        pass
    return None
