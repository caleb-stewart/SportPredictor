"""Fetch only public player statistics from settled games. Run inside the API environment."""

from __future__ import annotations

import json
import logging
import sys
import time

import httpx

from scripts.v4_feed import normalize, request_game


def main():
    logging.disable(logging.CRITICAL)
    with httpx.Client(timeout=15) as client:
        for game in json.loads(sys.argv[1]):
            try:
                row = normalize(game, request_game(client, game))
            except httpx.HTTPStatusError as exc:
                print(
                    json.dumps(
                        {"error": exc.response.status_code, "retry": exc.response.headers.get("retry-after")}
                    ),
                    flush=True,
                )
                break
            except httpx.RequestError:
                print(json.dumps({"error": "transport"}), flush=True)
                break
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                print(json.dumps({"skip": game["game_id"], "reason": type(exc).__name__}), flush=True)
            else:
                print(json.dumps(row), flush=True)
            time.sleep(0.75)


if __name__ == "__main__":
    main()
