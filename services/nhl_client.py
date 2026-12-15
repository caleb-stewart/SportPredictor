from __future__ import annotations

import datetime as dt
import json
import random
from email.utils import parsedate_to_datetime
import threading
import time
from typing import Any
from urllib.parse import urlencode

import httpx

from core.config import settings


class NhlClientError(RuntimeError):
    """Raised when the public NHL API or an NHL HTML report cannot be read."""


class _RateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        self._interval = 1.0 / max(float(requests_per_second), 0.1)
        self._lock = threading.Lock()
        self._last_request = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = self._interval - (now - self._last_request)
            if delay > 0:
                time.sleep(delay)
            self._last_request = time.monotonic()


def nhl_report_url(game_id: int | str, report_code: str, *, base_url: str | None = None) -> str:
    """Build the official NHL GS/FS report URL for a GameCenter id."""
    game_id_text = str(game_id).strip()
    if len(game_id_text) < 10 or not game_id_text.isdigit():
        raise NhlClientError(f"Unexpected NHL game id: {game_id!r}")
    season_start = int(game_id_text[:4])
    season_directory = f"{season_start}{season_start + 1}"
    report_code = report_code.strip().upper()
    if report_code not in {"GS", "FS"}:
        raise NhlClientError(f"Unsupported NHL report code: {report_code!r}")
    root = (base_url or settings.nhl_report_base_url).rstrip("/")
    return f"{root}/{season_directory}/{report_code}{game_id_text[-6:]}.HTM"


class NhlClient:
    """Small client for the official, unauthenticated NHL GameCenter API."""

    def __init__(
        self,
        *,
        timeout_seconds: int | None = None,
        requests_per_second: float | None = None,
    ) -> None:
        timeout = float(timeout_seconds or settings.nhl_ingest_timeout_seconds or 30)
        self._client = httpx.Client(base_url=settings.nhl_api_base_url.rstrip("/"), timeout=timeout)
        self._limiter = _RateLimiter(requests_per_second or settings.nhl_ingest_rps_limit or 3.0)
        self._schedule_cache: dict[str, list[dict[str, Any]]] = {}

    def close(self) -> None:
        """Release the HTTP connection pool after a batch import."""
        self._client.close()

    def __enter__(self) -> "NhlClient":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def _request(self, path: str) -> httpx.Response:
        for attempt in range(3):
            self._limiter.wait()
            try:
                response = self._client.get(path)
                response.raise_for_status()
                return response
            except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                retry_after = None
                if isinstance(exc, httpx.HTTPStatusError):
                    if exc.response.status_code not in {408, 429, 500, 502, 503, 504}:
                        raise NhlClientError(f"NHL request failed for {path}: {exc}") from exc
                    retry_after = exc.response.headers.get("Retry-After")
                if attempt == 2:
                    raise NhlClientError(f"NHL request failed after three attempts for {path}: {exc}") from exc
                delay = 2 ** attempt + random.uniform(0, 0.5)
                if retry_after:
                    try:
                        delay = max(delay, float(retry_after))
                    except ValueError:
                        try:
                            retry_at = parsedate_to_datetime(retry_after)
                        except (TypeError, ValueError):
                            pass
                        else:
                            delay = max(delay, (retry_at - dt.datetime.now(retry_at.tzinfo)).total_seconds())
                if delay > 60:
                    raise NhlClientError(f"NHL rate limit requires waiting {delay:.0f}s for {path}") from exc
                time.sleep(delay)
        raise AssertionError("NHL request loop did not return or raise")

    def _request_json(self, path: str) -> dict[str, Any]:
        try:
            payload = self._request(path).json()
        except ValueError as exc:
            raise NhlClientError(f"Invalid NHL JSON at {path}") from exc
        if not isinstance(payload, dict):
            raise NhlClientError(f"Expected an object from NHL API at {path}")
        return payload

    def _request_report(self, game_id: int | str, report_code: str) -> str:
        return self._request(nhl_report_url(game_id, report_code)).text

    @staticmethod
    def _day_games(games: Any, date_text: str) -> list[dict[str, Any]]:
        if not isinstance(games, list):
            raise NhlClientError(f"NHL schedule contains no game list for {date_text}")
        if any(not isinstance(game, dict) or not game.get("id") or
               not isinstance(game.get("homeTeam"), dict) or not isinstance(game.get("awayTeam"), dict) or
               game.get("gameDate", date_text) != date_text for game in games):
            raise NhlClientError(f"NHL schedule contains a malformed game for {date_text}")
        return [{**game, "gameDate": date_text} for game in games]

    def get_schedule_for_date(self, target_date: dt.date) -> list[dict[str, Any]]:
        target_date_text = target_date.isoformat()
        if target_date_text in self._schedule_cache:
            return self._schedule_cache[target_date_text]

        try:
            payload = self._request_json(f"/v1/schedule/{target_date_text}")
            for day in payload.get("gameWeek") or []:
                if isinstance(day, dict) and day.get("date"):
                    day_date = str(day["date"])
                    self._schedule_cache[day_date] = self._day_games(day.get("games"), day_date)
            if target_date_text in self._schedule_cache:
                return self._schedule_cache[target_date_text]
        except NhlClientError as exc:
            # A rate-limit response applies to both endpoints on this host.
            if isinstance(exc.__cause__, httpx.HTTPStatusError) and exc.__cause__.response.status_code in {403, 429}:
                raise

        score = self._request_json(f"/v1/score/{target_date_text}")
        if score.get("currentDate") != target_date_text:
            raise NhlClientError(f"NHL score feed did not identify the requested date {target_date_text}")
        games = self._day_games(score.get("games"), target_date_text)
        self._schedule_cache[target_date_text] = games
        return games

    def get_regular_season_dates(self, game_date: dt.date) -> tuple[dt.date, dt.date]:
        payload = self._request_json(f"/v1/schedule/{game_date.isoformat()}")
        try:
            start = dt.date.fromisoformat(payload["regularSeasonStartDate"])
            end = dt.date.fromisoformat(payload["regularSeasonEndDate"])
        except (KeyError, TypeError, ValueError) as exc:
            raise NhlClientError(f"NHL schedule did not provide season dates for {game_date}") from exc
        if not start <= game_date <= end:
            raise NhlClientError(f"NHL schedule returned a different season for {game_date}")
        return start, end

    def get_regular_season_team_report(self, season_id: int, report: str) -> list[dict[str, Any]]:
        if report not in {"summary", "powerplay", "faceoffwins"}:
            raise NhlClientError(f"Unsupported NHL team game report: {report}")
        url = f"{settings.nhl_stats_base_url.rstrip('/')}/team/{report}"
        sort = json.dumps([{"property": field, "direction": "ASC"} for field in ("gameId", "teamId")])
        rows: list[dict[str, Any]] = []
        total = None
        while total is None or len(rows) < total:
            params = {
                "isGame": "true",
                "isAggregate": "false",
                "cayenneExp": f"seasonId={season_id} and gameTypeId=2",
                "sort": sort,
                "start": len(rows),
                "limit": 100,
            }
            payload = self._request_json(f"{url}?{urlencode(params)}")
            page = payload.get("data")
            page_total = payload.get("total")
            if total is None:
                total = page_total
            if (not isinstance(total, int) or page_total != total or not isinstance(page, list)
                    or not page or any(not isinstance(row, dict) for row in page) or len(rows) + len(page) > total):
                raise NhlClientError(f"Incomplete NHL {report} report for season {season_id} at offset {len(rows)}")
            rows.extend(page)
        return rows

    def get_landing(self, game_id: int | str) -> dict[str, Any]:
        return self._request_json(f"/v1/gamecenter/{game_id}/landing")

    def get_team_game_stats(self, game_id: int | str) -> list[dict[str, Any]]:
        payload = self._request_json(f"/v1/gamecenter/{game_id}/right-rail")
        stats = payload.get("teamGameStats")
        if not isinstance(stats, list) or any(not isinstance(row, dict) for row in stats):
            raise NhlClientError(f"Missing NHL team game stats for {game_id}")
        return stats

    def get_boxscore(self, game_id: int | str) -> dict[str, Any]:
        return self._request_json(f"/v1/gamecenter/{game_id}/boxscore")

    def get_play_by_play(self, game_id: int | str) -> dict[str, Any]:
        return self._request_json(f"/v1/gamecenter/{game_id}/play-by-play")

    def get_game_summary_report(self, game_id: int | str) -> str:
        return self._request_report(game_id, "GS")

    def get_faceoff_summary_report(self, game_id: int | str) -> str:
        return self._request_report(game_id, "FS")
