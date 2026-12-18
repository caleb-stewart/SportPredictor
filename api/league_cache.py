"""Bounded last-good snapshots for anonymous league reads only."""

import datetime as dt
import logging
import re
import time
from collections import OrderedDict

from fastapi import Request, Response

from api import league_store

PUBLIC_READ = re.compile(
    r"/leagues(?:/(?:nhl|whl|ohl|lhjmq)/(?:"
    r"teams(?:/(?:[0-9]+/)?performance)?|games/[0-9]+|reports/daily(?:/[0-9-]+)?|"
    r"predictions/(?:next-slate|upcoming|replays|results(?:/by-day|/recent-days)?)"
    r"))?"
)
logger = logging.getLogger(__name__)


class LeagueSnapshots:
    """One bounded cache per API process. CORS wraps this middleware."""

    def __init__(self, budget=24 * 1024 * 1024, directory=league_store.DEFAULT_STORE):
        self.directory = directory
        self.budget = budget
        self.size = 0
        self.saved = OrderedDict()

    def remember(self, key, timestamp, body, ttl):
        if key in self.saved:
            self.size -= len(self.saved.pop(key)[2])
        self.saved[key] = (time.monotonic() + ttl, timestamp, body)
        self.size += len(body)
        while self.size > self.budget or len(self.saved) > 256:
            self.size -= len(self.saved.popitem(last=False)[1][2])

    def fallback(self, key):
        entry = self.saved.get(key)
        if not entry or entry[0] <= time.monotonic():
            saved = league_store.load(self.directory, key)
            if not saved:
                return None
            timestamp, body = saved
        else:
            _, timestamp, body = entry
        return Response(body, media_type="application/json", headers={
            "Cache-Control": "no-store", "X-Data-Source": "saved", "X-Data-As-Of": timestamp,
        })

    async def __call__(self, request: Request, call_next):
        path = request.url.path
        if (request.method != "GET" or not PUBLIC_READ.fullmatch(path)
                or any(k in request.headers for k in ("authorization", "cookie"))
                or len(request.scope["query_string"]) > 1024):
            return await call_next(request)
        key = (path, request.scope["query_string"])
        try:
            response = await call_next(request)
        except Exception:
            fallback = self.fallback(key)
            if fallback is None:
                raise
            logger.exception("Serving saved league data after a failed read of %s", path)
            return fallback
        if response.status_code >= 500:
            return self.fallback(key) or response
        if (response.status_code != 200 or "set-cookie" in response.headers
                or "cache-control" in response.headers or not response.headers.get("content-type", "").startswith("application/json")):
            return response
        seconds = league_store.ttl(path)
        timestamp = dt.datetime.now(dt.UTC).isoformat()
        response.headers["Cache-Control"] = f"public, max-age=0, s-maxage=5, stale-if-error={seconds}"
        response.headers["X-Data-As-Of"] = timestamp
        response.headers["X-Data-Source"] = "live"
        length = int(response.headers.get("content-length", -1))
        if not 0 < length <= min(self.budget, league_store.LIMIT):
            return response
        body = b"".join([chunk async for chunk in response.body_iterator])
        if key in league_store.READS and not league_store.valid(key, body):
            logger.warning("Incomplete response for %s", path)
            saved = self.fallback(key)
            if saved is not None:
                saved.background = response.background
                return saved
            del response.headers["X-Data-Source"]
            del response.headers["X-Data-As-Of"]
            response.headers["Cache-Control"] = "no-store"
        else:
            self.remember(key, timestamp, body, seconds)
        return Response(body, headers=dict(response.headers), background=response.background)
